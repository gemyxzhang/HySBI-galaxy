import numpy as np
import sys, os
import sbitools
import argparse
import pickle


#####
def k_cuts(args, pk, k=None, verbose=True):
    #if k is None:
        #k = np.load('/mnt/ceph/users/cmodi/contrastive/data/k-256.npy')
    condition = (k > args.kmin) & (k < args.kmax)
    pk = pk[..., condition]
    k = k[condition]
    if verbose: print("pk shape after k-cuts : ", pk.shape)
    return k, pk


def _add_offset(offset_amp, pk, seed):
    offset = offset_amp*np.random.uniform(1, 10, pk.shape[0])
    offset = offset.reshape(pk.shape[0], 1) # different offset for sim & HOD realization
    pk = pk + offset
    return pk, offset

def add_offset(args, pk, seed=None, verbose=True):
    if seed is not None: np.random.seed(seed)
    if args.offset_amp:
        if verbose: print(f"Offset power spectra with amplitude: {args.offset_amp}")
        pk, offset = _add_offset(args.offset_amp, pk, seed)
    else:
        offset = None
    return pk, offset


def _ampnorm(ampnorm, pk):
    pk /= pk[..., ampnorm:ampnorm+1]
    return pk

def normalize_amplitude(args, pk, verbose=True):
    if args.ampnorm:
        pk = _ampnorm(args.ampnorm, pk)
        if verbose: print(f"Normalize amplitude at scale-index: {args.ampnorm}")
    return pk


def process_pk(args, k, pk, verbose=True):
    #Offset here
    pk, offset = add_offset(args, pk, verbose=verbose)
    #k cut
    k, pk = k_cuts(args, pk, k, verbose=verbose)
    # Normalize at large scales
    pk = normalize_amplitude(args, pk, verbose=verbose)

    if args.pktype == 'rsd': 
        pk = pk.reshape((*pk.shape[:-2], -1))  # concatenate multipoles 
    
    return k, pk, offset


def lh_features(args, masks_ngal, verbose=True, dk=1):
    assert args.pktype in ['real', 'rsd'], "pktype must be either 'real' or 'rsd'"
    filename = 'power.npy' if args.pktype == 'real' else 'power_ell.npy'

    pk = [] 
    for i in range(2000): 
        pk_temp = np.load(args.path + f'/{i:04d}/{filename}')[masks_ngal[i]]
        pk += list(pk_temp)
    pk = np.array(pk)
    if args.pktype == 'rsd': pk = pk[..., :args.ell//2+1]
    k = np.load(args.path + '/0000/k.npy')

    if args.pktype == 'rsd': pk = pk.swapaxes(-1, -2)  # power_ell saved with shape nhod x nkbins x 3 
    '''
    if pktype == 'real': 
        if dk != 1: #factor which with bin-width for 1Gpc/h is multiplied, default is 1
            pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{dk:n}/' + f'{i:04d}/power.npy') for i in range(2000)])
            k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{dk:n}/0000/k.npy')
        else:
            #pk = np.load('/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/pk.npy')
            pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
            k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
    
    elif pktype == 'rsd':
        if dk != 1: #factor which with bin-width for 1Gpc/h is multiplied, default is 1
            pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{dk:n}/' + f'{i:04d}/power_ell.npy').T for i in range(2000)])
            k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{dk:n}/0000/k.npy')
        else:
            pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power_ell.npy').T for i in range(2000)])
            k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
    '''
    if verbose: print("Loaded power spectrum data with shape : ", pk.shape)

    return process_pk(args, k, pk, verbose)       



def cosmolh_params():
    #
    cosmo_params = sbitools.quijote_params()[0]
    #ncosmop = cosmo_params.shape[-1]
    return cosmo_params


def hod_params(args, masks_ngal):
    
    hodps = [] 
    for i in range(2000): 
        hodps_temp = np.load(args.path + f'/{i:04d}/hodp.npy')[masks_ngal[i]]
        hodps += list(hodps_temp)
    #hodps = np.array([np.load(args.path + f'/{i:04d}/hodp.npy')[masks_ngal[i]] for i in range(2000)])
    
    return np.array(hodps) 

def get_ngal_masks(args): 
    ngalmin, ngalmax = args.ngalmin, args.ngalmax
    if os.path.exists(args.path + f'mask_ngal{ngalmin:.1E}to{ngalmax:.1E}.npy'): 
        masks_ngal = np.load(args.path + f'mask_ngal{ngalmin:.1E}to{ngalmax:.1E}.npy')
    else: 
        masks_ngal = [] 
        for i in range(2000): 
            ngals = np.load(f'{args.path}/{i:04d}/gals.npy')[:, 0]
            is_in_ngal_range = (ngals > ngalmin) & (ngals < ngalmax)
            masks_ngal.append(is_in_ngal_range)
        np.save(args.path + f'mask_ngal{ngalmin:.1E}to{ngalmax:.1E}.npy', masks_ngal)
    return masks_ngal

def loader(args, return_k=False, dk=1):
    """
    Data:
    power spectrum multipoles and ngals
    Offset multipoles with a random constant amplitude scaled with offset_amp.
    """
    
    masks_ngal = get_ngal_masks(args)
    k, features, offset = lh_features(args, masks_ngal=masks_ngal, dk=dk)
    params = cosmolh_params()
    if hasattr(args, 'inds_cp'): params = params[:, args.inds_cp]
    hodps = hod_params(args, masks_ngal) 
    nhodp = hodps.shape[-1]
    #hodps = sbitools.minmax(hodps.reshape(-1, nhodp), log_transform=False)[0]  # shape (#cosmo x #hod_percosmo, #hod params)
    hodps = sbitools.minmax(hodps, log_transform=False)[0]
    
    if offset is not None:
        print("offset shape: ", offset.shape)
        params = np.concatenate([params, offset], axis=-1)
        print("Params shape after adding offset: ", params.shape)
        
    #params = np.tile(params[:,None,:], (1, len(features[0]), 1)) 
    #params = np.repeat(params, len(features[0]), axis=0)    # account for multiple samples for each param 
    #features = features.reshape([np.prod(features.shape[:-1]), features.shape[-1]])  # flatten all but last dimension 
    params = np.repeat(np.array(params), masks_ngal.sum(axis=1), axis=0)
    if not hasattr(args, 'cp_only') or not args.cp_only: params = np.concatenate([params, hodps], axis=-1)
    
    if return_k:
        return k, features, params, masks_ngal.sum(axis=1)
    else:
        return features, params, masks_ngal.sum(axis=1)



def folder_path(cfgd, verbose=True):
    cuts = cfgd['datacuts']
    run = cfgd['analysis']
    analysis_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/networks/{run['alg']}/{run['hod_model']}/{run['pktype']}/"
    
    if run['pktype'] == 'real': cuts.pop('ell', 'no ell key in real power spectra')

    #folder name is decided by data-cuts imposed
    folder = ''
    for key in sorted(cuts):
        if cuts[key]:
            if verbose: print("key-val pair : ", key, str(cuts[key]))
            if type(cuts[key]) == bool: folder = folder + f"{key}"
            else: folder = folder + f'{key}{cuts[key]}'
            folder += '-'

    if 'inds_cp' in run: folder = folder[:-1] + f"-{len(run['inds_cp'])}cp/"
    if 'cp_only' in run and run['cp_only']: folder = folder[:-1] + f"-cponly/"
    folder = folder[:-1] + f"{run['suffix']}/"

    return analysis_path + folder
