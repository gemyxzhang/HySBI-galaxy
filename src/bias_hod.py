from tqdm import trange 
import numpy as np 
import os, sys 

sys.path.append('../src/sbi/')
from sbitools import quijote_params


inds_field = [2, 0, 6, 3]

def loader(path, idx0=0, idx1=2000, simtype='LHC', ngal_bounds=None, filename='bias_fits', 
           field_bias=False, suffix='', reload=False, save=True): 
    if reload or not os.path.exists(f'{path}/biases{suffix}.npy'): 
        hodps, biases, nhods = [], [], []
        for i in trange(idx0, idx1): 
            if os.path.exists(f'{path}/{i:04d}/{filename}{suffix}.npy'): 
                bfits = np.load(f'{path}/{i:04d}/{filename}{suffix}.npy')
                hodp = np.load(f'{path}/{i:04d}/hodp.npy')
                ngals = np.load(f'{path}/{i:04d}/gals.npy')[:, 0]

                b = bfits[:, 0, :]  # take the bias fit with min loss
                if field_bias: 
                    b = np.concatenate([np.load(f'{path}/{i:04d}/biases.npy')[:, inds_field], b], axis=1)

                if ngal_bounds is not None:
                    is_in_ngal_range = (ngals > ngal_bounds[0]) & (ngals < ngal_bounds[1])
                    b = b[is_in_ngal_range]
                    hodp = hodp[is_in_ngal_range]

                biases += list(b) 
                hodps += list(hodp)
                nhods.append(len(hodp))
            else: 
                nhods.append(0)
                
        hodps = np.array(hodps)
        biases = np.array(biases)
    
        if save: 
            np.save(f'{path}/biases{suffix}.npy', biases)
            np.save(f'{path}/hodps_bias{suffix}.npy', hodps)
    else: 
        print('loading existing biases and hodps')
        biases = np.load(f'{path}/biases{suffix}.npy', allow_pickle=True)
        hodps = np.load(f'{path}/hodps_bias{suffix}.npy', allow_pickle=True)

    if simtype == 'LHC': 
        if reload or not os.path.exists(f'{path}/cps_bias{suffix}.npy'): 
            cps, _ = quijote_params() 
            cps = np.repeat(np.array(cps), nhods, axis=0)
            if save: np.save(f'{path}/cps_bias{suffix}.npy', cps)
        else: 
            cps = np.load(f'{path}/cps_bias{suffix}.npy', allow_pickle=True)

        return cps, hodps, biases
    else: 
        return hodps, biases
    

def folder_path(args, analysis_path): 
    '''
    Set up the analysis path for the bias prior learning

    Args: 
    - args: argparse object (contains hod_cond, field, pktype, ngalmin, ngalmax, path)
    - analysis_path: str (path to save the analysis results)

    Returns:
    - analysis_path: str (path to save the analysis results)
    '''
    
    analysis_path += 'bias_hodpcp/' if args.hod_cond else 'bias_cp/'
    analysis_path += f'fieldpk_{args.pktype}/' if args.field else f'pk_{args.pktype}/'
    if args.pktype == 'rsd' and args.ell < 4: analysis_path += f'ell{args.ell}/'
    analysis_path += '-'.join(os.path.dirname(args.path).split('/')[-2:]) + f'-ngal{args.ngalmin:.1E}to{args.ngalmax:.1E}'

    return analysis_path