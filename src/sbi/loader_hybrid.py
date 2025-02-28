import numpy as np
import sbitools
import pickle
import os 

#####
def k_cuts(args, pk, k, verbose=True):
    '''
    ikmin = np.where(k>args.kmin)[0][0]
    ikmax = np.where(k>args.kmax)[0][0]
    if M is not None: M = M[ikmin:ikmax, ikmin:ikmax]
    pk = pk[..., ikmin:ikmax]
    k = k[ikmin:ikmax]
    '''
    condition = (k > args.kmin) & (k < args.kmax)
    k = k[condition]
    # rsd case 
    if np.shape(pk)[-1] > len(condition): 
        condition = np.tile(condition, np.shape(pk)[-1]//len(condition))
    pk = pk[..., condition]
    
    if verbose: print("pk shape after k-cuts : ", pk.shape)
    return k, pk


def _add_offset(offset_amp, pk, seed):
    offset = offset_amp*np.random.uniform(1, 10, np.prod(pk.shape[:2]))
    offset = offset.reshape(pk.shape[0], pk.shape[1]) # different offset for sim & HOD realization
    pk = pk + offset[..., None] #add k dimension
    return pk, offset


def add_offset(args, pk, seed=None, verbose=True):
    if seed is not None: np.random.seed(seed)
    if args.offset_amp:
        if verbose: print(f"Offset power spectra with amplitude: {args.offset_amp}")
        pk, offset = _add_offset(args.offset_amp, pk, seed)
    else:
        offset = None
    return pk, offset


def process_pk(args, k, pk, M=None, pktype='real', verbose=True):
    #Offset here
    #pk, offset = add_offset(args, pk, verbose=verbose)
    offset = None

    if pktype == 'rsd': 
        pk = pk.reshape((*pk.shape[:-2], -1))  # concatenate multipoles 
        
    if M is not None: 
        pk = pk @ M
        if verbose: print("Multiplying power spectra with PBC matrix")

    #k cut
    k, pk = k_cuts(args, pk, k, verbose=verbose)

    return k, pk, offset


def _parse_pk_args(args, masks_ngal, type='sub'):
    assert args.pktype in ['real', 'rsd'], "pktype must be either 'real' or 'rsd'"
    assert type in ['sub', 'full'], "type must be either 'sub' or 'full'"

    filename = 'power.npy' if args.pktype == 'real' else 'power_ell.npy'
    path = args.path_sub if type == 'sub' else args.path 

    pk = [] 
    for i in range(2000): 
        pk_temp = np.load(path + f'/{i:04d}/{filename}')[masks_ngal[i]]
        pk += list(pk_temp)
    pk = np.array(pk)
    if args.pktype == 'rsd': pk = pk[..., :args.ell//2+1]
    k = np.load(path + '/0000/k.npy')
    #pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated-pad/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
    #k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated-pad/zheng07/0000/k.npy')
    
    return k, pk


def lh_features(args, masks_ngal, seed=99, verbose=True):
    '''
    Load pk between ksplit and kmax (small scales) from subvol data if args.splits > 1 
    '''
    M = None 
    if args.splits > 1:
        k, pk = _parse_pk_args(args, masks_ngal, type='sub')        
        
        if args.pktype == 'real': 
            m_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/analysis/PBC_matrix_f{args.splits}_kmin0.0063dk0.0063/"
            ms = [np.load(m_path + f'M{i}.npy') for i in range(100)]
            M = np.linalg.inv(np.mean(ms, 0))
        else: 
            m_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/analysis/PBC_matrix_rsd_f{args.splits}_kmin0.0063dk0.0063/"
            ind_cut = (args.ell//2 + 1)*len(k)
            ms = [np.load(m_path + f'M{i}.npy')[:ind_cut, :ind_cut] for i in range(100)] 
            M = np.linalg.inv(np.mean(ms, 0))
        print("Loaded PBC matrix with shape : ", M.shape)

        if args.nsubs == 1:
            pk = pk[:, :1]
        else:
            np.random.seed(seed)
            pk2 = []
            for i in range(pk.shape[0]): # iterate over all sims  
                #pk2j = [] 
                #for j in range(pk.shape[1]): # iterate over all hods 
                idx = np.random.choice(np.arange(args.splits**3), args.nsubs, replace=False)  # randomly pick nsub subvols 
                if args.meanf : #take mean of all sub-boxes
                    pk2.append(np.expand_dims(pk[i][idx].mean(axis=0), axis=0))
                else: 
                    pk2.append(pk[i][idx])
                        
                #pk.append(pk2)
            pk = np.array(pk2)
            
    elif args.splits == 1:
        k, pk = _parse_pk_args(args, masks_ngal, type='full')
        #pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
        #k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
        pk = np.expand_dims(pk, axis=1) 
        
    print("Loaded power spectrum data with shape : ", pk.shape)
    small_args = {'kmin': args.ksplit, 'kmax': args.kmax, 'offset_amp': args.offset_amp}
    small_args = sbitools.Objectify(small_args)

    if args.pktype == 'rsd': pk = pk.swapaxes(-1, -2) 
    return process_pk(small_args, k, pk, M=M, pktype=args.pktype, verbose=verbose)


def pkcond(args, masks_ngal, dk=1, verbose=True):
    '''
    loading full-sim pk info between kmin and ksplit (large scale) as conditioning of sbi 
    '''
    
    k, pk = _parse_pk_args(args, masks_ngal, type='full')
    '''
    if dk != 1: #factor which with bin-width for 1Gpc/h is multiplied, default is 1
        pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{args.dk}/' + f'{i:04d}/power.npy') for i in range(2000)])
        k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{args.dk}/0000/k.npy')
    else: 
        pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
        #pk = pk.reshape((-1, pk.shape[-1])) 
        k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
    '''
    print("Loaded power spectrum conditioning data with shape : ", pk.shape)
    large_args = {'kmax': args.ksplit, 'kmin': args.kmin, 'offset_amp': args.offset_amp}
    large_args = sbitools.Objectify(large_args)
    
    # to standardize the loaded pk with standard scaler
    pk, scaler = sbitools.standardize(pk, log_transform=args.logit_cond)
    
    if args.standardize_cond:
        fname = f"scaler_cond.pkl"
        try:
            scaler = sbitools.load_scaler(args.analysis_path, fname=fname)
            pk = sbitools.standardize(pk, scaler=scaler, log_transform=args.logit_cond)[0]
        except Exception as e:
            print("EXCEPTION occured in loading scaler for conditioning", e)
            print("Fitting for the scaler and saving it")
            pk, scaler = sbitools.standardize(pk, log_transform=args.logit_cond)
            with open(args.analysis_path + fname, "wb") as handle:
                pickle.dump(scaler, handle)
          
    if args.pktype == 'rsd': pk = pk.swapaxes(-1, -2) 
    return process_pk(large_args, k, pk, pktype=args.pktype, verbose=verbose)


def cosmolh_params():
    #
    cosmo_params = sbitools.quijote_params()[0]
    return cosmo_params


def hod_params(args, masks_ngal):
    if (args.splits == 1): path = args.path_sub 
    else: path = args.path_sub.format(args.splits)

    # ensure hod parameters are same between full box and subbox
    assert np.array_equal(np.load(path + f'/0000/hodp.npy')[0], np.load(args.path + f'/0000/hodp.npy')[0]), "hod parameters have to be same between full box and subbox"
    
    hodps = [] 
    for i in range(2000): 
        hodps_temp = np.load(path + f'/{i:04d}/hodp.npy')[masks_ngal[i]]
        hodps += list(hodps_temp)
    
    #nhodp = hodps.shape[-1]
    #hodps_scaled = sbitools.minmax(hodps.reshape(-1, nhodp), log_transform=False)[0]  # shape (#cosmo x nhod, #hod params) 
    try:
        scaler = sbitools.load_scaler(args.path, fname=f'scaler_hodp_ngal{args.ngalmin:.1E}to{args.ngalmax:.1E}.pkl')
        hodps_scaled = sbitools.minmax(hodps, scaler=scaler, log_transform=False)[0]
    except: 
        print("Fitting and saving scaler for hod parameters")
        hodps_scaled, scaler = sbitools.minmax(hodps, log_transform=False)  # shape (#hods, #hod params) 
        sbitools.save_scaler(scaler, args.path, fname=f'scaler_hodp_ngal{args.ngalmin:.1E}to{args.ngalmax:.1E}.pkl')

    print('scaler min, scale for hodp: ', scaler.min_, scaler.scale_, flush=True)
    
    return hodps, hodps_scaled 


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

        masks_ngal = np.array(masks_ngal)
    return masks_ngal


def loader(args, return_k=False):
    """
    Data:
    """
    if args.offset_amp:
        print("offset is currently disabled for hybrid version")
        raise NotImplementedError    

    nsubs = args.nsubs
    if  (args.splits == 1) or args.meanf: nsubs = 1

    # load masks for ngal cuts
    masks_ngal = get_ngal_masks(args)
        
    # load small-scale data (from subvol if more than 1 split) 
    k, features, offset = lh_features(args, masks_ngal=masks_ngal) # if args.meanf: gets mean over all subboxes 
                                    # features shape: (#cosmo, nhod, 1, #kbin) if args.meanf else (#cosmo, nhod, #subvol, #kbin)
    # load large-scale data for sbi conditioning (from full-sim) 
    k_cond, conditioning, _ = pkcond(args, masks_ngal=masks_ngal)  # conditioning shape: (#cosmo, nhod, #kbin) 
    params = cosmolh_params()  # cosmo params 
    
    ## add hod params 
    _, hodps = hod_params(args, masks_ngal=masks_ngal) # shape (#hods, #hod params) 
    #hodps = np.tile(hodps[:,None,:], (1,nsubs,1))  # repeat hodps for each subvol 
    
    # repeat cosmo params nhod*#subvol times 
    #params = np.repeat(params, np.prod(features.shape[1:3]), axis=0).reshape(list(features.shape[:3]) + [-1]) 
    params = np.repeat(np.array(params), masks_ngal.sum(axis=1), axis=0)
    #conditioning = np.tile(conditioning[:,None,:], (1,nsubs,1))  # repeat conditioning pk for each subvol 
    
    # params to condition the features in sbi 
    params = np.concatenate([params, hodps, conditioning], axis=-1)
    params = np.tile(params[:,None,:], (1, nsubs, 1))
    
    if offset is not None:
        print("offset shape: ", offset.shape)
        params = np.concatenate([params, offset[..., None]], axis=-1)
        print("Params shape after adding offset: ", params.shape)
                    
    if return_k:
        return k, k_cond, features, params, masks_ngal.sum(axis=1)
    else:
        return features, params, masks_ngal.sum(axis=1)



def folder_path(cfgd, verbose=True):
    cuts = cfgd['datacuts']
    run = cfgd['analysis']
    analysis_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/networks/hybrid/{run['hod_model']}/{run['pktype']}/"

    if run['pktype'] == 'real': cuts.pop('ell', 'no ell key in real power spectra')
    
    #folder name is decided by data-cuts imposed
    folder = ''
    for key in sorted(cuts):
        if cuts[key]:
            if verbose: print("key-val pair : ", key, str(cuts[key]))
            if type(cuts[key]) == bool: folder = folder + f"{key}"
            else: folder = folder + f'{key}{cuts[key]}'
            folder += '-'
    folder = folder[:-1] + f"{run['suffix']}/"

    return analysis_path + folder