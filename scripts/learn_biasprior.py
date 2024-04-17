import wandb 
import sys, os 
import argparse
import numpy as np 
from sklearn.preprocessing import StandardScaler
from ruamel import yaml
import pickle 

sys.path.append('../src/')
from bias_hod import loader 
from utils import set_seed

sys.path.append('../src/sbi/')
import sbitools 

parser = argparse.ArgumentParser(description='Process arguments for informative bias prior.')
parser.add_argument('--field', action='store_true', help='use field bias')
parser.add_argument('--pktype', type=str, default='rsd', choices=['rsd', 'real'], help='type of power spectrum')
parser.add_argument('--hod_cond', action='store_true', help='get bias probability conditioned on hod')
parser.add_argument('--lb_ngal', type=float, default=2.5e5, help='lower bound on galaxy number')
parser.add_argument('--ub_ngal', type=float, default=1e6, help='upper bound on galaxy number')
parser.add_argument('--data_path', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/zheng07/', help='path to data')
parser.add_argument('--nruns', type=int, default=20, help='number of runs')
args = parser.parse_args()

fname = f'biases_pk_{args.pktype}_partial' if args.field else f'biases_pk_{args.pktype}_full'
cps, hodps, biases = loader(args.data_path, simtype='LHC', ngal_bounds=(args.lb_ngal, args.ub_ngal), field_bias=args.field, 
                            filename=fname, suffix='', reload=True, save=False)

# set up analysis path 
analysis_path = '/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/' 
analysis_path += 'bias_hodpcp/' if args.hod_cond else 'bias_cp/'
analysis_path += f'fieldpk_{args.pktype}/' if args.field else f'pk_{args.pktype}/'
analysis_path += '-'.join(os.path.dirname(args.data_path).split('/')[-2:]) + f'-ngal{args.lb_ngal:.1E}to{args.ub_ngal:.1E}'
os.makedirs(analysis_path, exist_ok=True)

# log the shot noise 
biases_copy = biases.copy()
if args.pktype == 'rsd': biases_copy[:, -3] = np.log10(biases_copy[:, -3])
else: biases_copy[:, -2] = np.log10(biases_copy[:, -2])

# standardize the biases and hodps and save the scalers 
try:
    scaler_hodp = sbitools.load_scaler(analysis_path, fname='scaler_hodp.pkl')
    hodps_scaled = sbitools.standardize(hodps, scaler=scaler_hodp, log_transform=False)[0]
    scaler_bias = sbitools.load_scaler(analysis_path, fname='scaler_bias.pkl')
    biases_scaled = sbitools.standardize(biases_copy, scaler=scaler_bias, log_transform=False)[0]
except Exception as e:
    print("EXCEPTION occured in loading scaler", e)
    print("Fitting for the scaler and saving it")
    hodps_scaled, scaler_hodp = sbitools.standardize(hodps, log_transform=False)
    sbitools.save_scaler(scaler_hodp, analysis_path, fname='scaler_hodp.pkl')
    biases_scaled, scaler_bias = sbitools.standardize(biases_copy, log_transform=False)
    sbitools.save_scaler(scaler_bias, analysis_path, fname='scaler_bias.pkl') 

prior_bias = sbitools.sbi_prior(biases_scaled, offset=0)

features = biases_scaled
params = np.concatenate([hodps_scaled, cps], axis=-1) if args.hod_cond else cps

sweep_configuration = {
    "project": "hysbi",
    "method": "bayes",
    "metric": {"goal": "maximize", "name": "best_validation_log_prob"},
    "parameters": {
        "nhidden": {"values": [8, 16, 32, 64]},
        "nblocks": {"values": [1, 2, 4]},
        "ntransforms": {"values": [4, 5, 6]},
        "lr": {"min": 0.0001, "max": 0.01},
        "batch": {"values": [16, 32, 64]}, 
        'model': {"values": ['maf']},
    },
}

# Initialize sweep by passing in config.
sweep_id = wandb.sweep(sweep=sweep_configuration, project="hysbi")

cfgd = {'train_fraction': 0.9, 
        'validation_fraction': 0.1, 
        'alg': 'snle', 
        'prior_offset': 0.0,
        'standardize': False,}
cfgd['data_path'] = args.data_path
cfgd['analysis_path'] = analysis_path
cfgd['model_path'] = analysis_path + f'/{sweep_id}/'
os.makedirs(cfgd['model_path'], exist_ok=True)
cfgd = sbitools.Objectify(**cfgd)

config_path = f'{cfgd.model_path}/sweep_config.yaml'
with open(config_path, 'w') as outfile: yaml.dump(cfgd, outfile)

def train_flow(config=None): 
    set_seed(0, torch=False)
    with wandb.init(config=config) as run:
        cfgm = run.config 
        cfgm.retrain = True

        print("running for model name : ", run.name, flush=True)
        cfgm.model_path = f"{cfgd.model_path}/{run.name}/"
        os.makedirs(cfgm.model_path, exist_ok=True)

        data, posterior, inference, summary = sbitools.analysis(cfgd, cfgm, features, params, counts=None, verbose=False)
        '''
        cfg = run.config 
        posterior, inference, summary = sbi(biases_scaled, cps,
                                            prior_bias,
                                            alg = 'snle',
                                            model='maf',
                                            nlayers=cfg.nlayers,
                                            nhidden=cfg.nhidden,
                                            nblocks=cfg.nblocks,
                                            batch_size=cfg.batch_size,
                                            lr=cfg.lr,
                                            validation_fraction=0.2,
                                            summarize=True,
                                            verbose=True)
        '''
        # Make the loss and optimizer
        for i in range(len(summary['train_log_probs'])):
            metrics = {"train_log_probs": summary['train_log_probs'][i],
                   "validation_log_probs": summary['validation_log_probs'][i]}
            wandb.log(metrics)
        wandb.run.summary["best_validation_log_prob"] = summary['best_validation_log_prob']
        print(wandb.run.summary["best_validation_log_prob"], flush=True)
        
    

# Start sweep job.
wandb.agent(sweep_id, function=train_flow, count=args.nruns)