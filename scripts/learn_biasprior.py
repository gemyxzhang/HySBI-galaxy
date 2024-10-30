import wandb 
import sys, os 
import argparse
import numpy as np 
from sklearn.preprocessing import StandardScaler
from ruamel import yaml
import pickle 

sys.path.append('../src/')
from bias_hod import loader, folder_path

sys.path.append('../src/sbi/')
import sbitools 

parser = argparse.ArgumentParser(description='Process arguments for informative bias prior.')
parser.add_argument('--alg', type=str, default='snpe', choices=['snle', 'snre', 'snpe'], help='algorithm to use')
parser.add_argument('--field', action='store_true', help='use field bias')
parser.add_argument('--ell', type=int, default=4, help='up to which ell to fit')
parser.add_argument('--log_pshot', action='store_true', help='log transform shot noise')
parser.add_argument('--no_counterterm', action='store_true', help='do not include counterterms')
parser.add_argument('--pktype', type=str, default='rsd', choices=['rsd', 'real'], help='type of power spectrum')
parser.add_argument('--hod_cond', action='store_true', help='get bias probability conditioned on hod')
parser.add_argument('--cosmo_cond', action='store_true', help='get bias probability conditioned on cosmology')
parser.add_argument('--ngalmin', type=float, default=2.5e5, help='lower bound on galaxy number')
parser.add_argument('--ngalmax', type=float, default=1e6, help='upper bound on galaxy number')
parser.add_argument('--path', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/zheng07/', help='path to data')
parser.add_argument('--path_hodscaler', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/zheng07/', help='path to hod scaler')
parser.add_argument('--nruns', type=int, default=20, help='number of runs')
parser.add_argument('--sample_fraction', type=float, default=1.0, help='fraction of samples to use')
args = parser.parse_args()

fname = f'biases_pk_{args.pktype}_partial' if args.field else f'biases_pk_{args.pktype}_full'
if args.pktype == 'rsd' and not args.field and args.ell < 4: fname += f'_ell{args.ell}'
cps, hodps, biases = loader(args.path, simtype='LHC', ngal_bounds=(args.ngalmin, args.ngalmax), field_bias=args.field, 
                            filename=fname, suffix='', reload=True, save=False)
if args.sample_fraction < 1.0: 
    n_incre = int(1/args.sample_fraction)
    cps, hodps, biases = cps[::n_incre], hodps[::n_incre], biases[::n_incre]

# set up analysis path 
analysis_path = '/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/' 
analysis_path = folder_path(args, analysis_path, suffix='')
os.makedirs(analysis_path, exist_ok=True)

# log the shot noise 
biases_copy = biases.copy()
if args.log_pshot: 
    if args.pktype == 'rsd': biases_copy[:, -3] = np.log10(biases_copy[:, -3])
    else: biases_copy[:, -2] = np.log10(biases_copy[:, -2])
if args.no_counterterm: biases_copy = biases_copy[:, :4]

# standardize the biases and hodps and save the scalers 
try:
    #scaler_hodp = sbitools.load_scaler(analysis_path, fname='scaler_hodp.pkl')
    #hodps_scaled = sbitools.standardize(hodps, scaler=scaler_hodp, log_transform=False)[0]
    scaler_hodp = sbitools.load_scaler(args.path_hodscaler, fname=f'scaler_hodp_ngal{args.ngalmin:.1E}to{args.ngalmax:.1E}.pkl')
except Exception as e:
    print("EXCEPTION occured in loading hod scaler", e)
    print("Getting an existing hod scaler from the directory")
    scaler_name = [f for f in os.listdir(args.path_hodscaler) if 'scaler_hodp' in f]
    if len(scaler_name) == 0: sys.exit("No hod scaler found in the directory")
    else: scaler_name = scaler_name[0]
    print("Loading the scaler from the file: ", scaler_name)
    scaler_hodp = sbitools.load_scaler(args.path_hodscaler, fname=scaler_name)
    
hodps_scaled = sbitools.minmax(hodps, log_transform=False, scaler=scaler_hodp)[0]
sbitools.save_scaler(scaler_hodp, analysis_path, fname='scaler_hodp.pkl')

try: 
    scaler_bias = sbitools.load_scaler(analysis_path, fname='scaler.pkl')
    biases_scaled = sbitools.standardize(biases_copy, scaler=scaler_bias, log_transform=False)[0]
except Exception as e:
    print("EXCEPTION occured in loading scaler", e)
    print("Fitting for the scaler and saving it")
    biases_scaled, scaler_bias = sbitools.standardize(biases_copy, log_transform=False)
    sbitools.save_scaler(scaler_bias, analysis_path, fname='scaler.pkl')

prior_bias = sbitools.sbi_prior(biases_scaled, offset=0)

# features = biases_scaled
# params = np.concatenate([cps, hodps_scaled], axis=-1) if args.hod_cond else cps
params = biases_scaled
if args.cosmo_cond and args.hod_cond: features = np.concatenate([cps, hodps_scaled], axis=-1)
elif args.cosmo_cond: features = cps
elif args.hod_cond: features = hodps_scaled
else: Exception("No conditioning on cosmology or hod")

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
        'alg': args.alg, 
        'prior_offset': 0.0,
        'standardize': False,
        'log_pshot': args.log_pshot,}
cfgd['data_path'] = args.path
cfgd['analysis_path'] = analysis_path
cfgd['model_path'] = analysis_path + f'/{sweep_id}/'
os.makedirs(cfgd['model_path'], exist_ok=True)

cfgd['sweep'] = {'id': sweep_id}
config_path = cfgd['model_path'] + '/sweep_config.yaml'
with open(config_path, 'w') as outfile: yaml.dump(cfgd, outfile) 

cfgd = sbitools.Objectify(**cfgd)

def train_flow(config=None): 
    sbitools.set_seed(0)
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
        wandb.log({'output_directory': cfgm.model_path})
        
    

# Start sweep job.
wandb.agent(sweep_id, function=train_flow, count=args.nruns)