import numpy as np
#import matplotlib.pyplot as plt
import sys, os
import wandb
import yaml

sys.path.append('../../src/sbi/')
import sbitools
import loader_pk #, loader_pk_splits, loader_wv, loader_wv_splits

wandb.login()

## Parse arguments
config_data = sys.argv[1]
nmodels = int(sys.argv[2])
#summary = sys.argv[3]
cfgd_dict = yaml.load(open(f'{config_data}'), Loader=yaml.Loader)
sweep_id = cfgd_dict['sweep']['id']
print(sweep_id)

cuts = cfgd_dict['datacuts']
args = {}
for i in cfgd_dict.keys():
    args.update(**cfgd_dict[i])
cfgd = sbitools.Objectify(**args)

loader = loader_pk
summary = 'pk' 
'''
if summary == 'pk':
    if 'splits' in config_data: 
        loader = loader_pk_splits
    else:
        loader  = loader_pk
elif summary == 'wavelets':
    if 'splits' in config_data: 
        loader = loader_wv_splits
    else:
        loader  = loader_wv
else:
    print("Loader could not be determined. Exiting")
    sys.exit()
'''


cfgd.analysis_path = loader.folder_path(cfgd_dict)
cfgd.model_path = cfgd.analysis_path + f'/{sweep_id}/'
os.makedirs(cfgd.model_path, exist_ok=True)
print("\nWorking directory : ", cfgd.model_path, flush=True)
os.system(f'cp {config_data} {cfgd.model_path}')
##


#############
features, params, counts = loader.loader(cfgd)
print("Features shape: ", features.shape, flush=True)
print("Params shape: ", params.shape, flush=True)

#####
#############
def train_sweep(config=None):

    
    with wandb.init(config=config) as run:

        # Copy your config 
        cfgm = wandb.config
        cfgm = sbitools.Objectify(**cfgm)
        cfgm.retrain = True

        print("running for model name : ", run.name, flush=True)
        cfgm.model_path = f"{cfgd.model_path}/{run.name}/"
        os.makedirs(cfgm.model_path, exist_ok=True)

        data, posterior, inference, summary = sbitools.analysis(cfgd, cfgm, features, params, counts=counts, verbose=False)

        # Make the loss and optimizer
        for i in range(len(summary['train_log_probs'])):
            metrics = {"train_log_probs": summary['train_log_probs'][i],
                   "validation_log_probs": summary['validation_log_probs'][i]}
            wandb.log(metrics)
        wandb.run.summary["best_validation_log_prob"] = summary['best_validation_log_prob']
        print(wandb.run.summary["best_validation_log_prob"], flush=True)
        wandb.log({'output_directory': cfgm.model_path})
               


if __name__ == '__main__':

    print(f"run for {nmodels} models", flush=True)
    wandb.agent(sweep_id=sweep_id, function=train_sweep, count=nmodels, project='hysbi')