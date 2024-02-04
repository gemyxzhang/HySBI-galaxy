import numpy as np
import sbitools
import pickle

#####
def k_cuts(args, pk, k, verbose=True):
    ikmin = np.where(k>args.kmin)[0][0]
    ikmax = np.where(k>args.kmax)[0][0]
    pk = pk[..., ikmin:ikmax]
    k = k[ikmin:ikmax]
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


def process_pk(args, k, pk, verbose=True):
    #Offset here
    pk, offset = add_offset(args, pk, verbose=verbose)
    #offset = None
    #k cut
    k, pk = k_cuts(args, pk, k, verbose=verbose)

    return k, pk, offset


def _parse_pk_args(args):
    
    pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated-pad/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
    k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated-pad/zheng07/0000/k.npy')
    
    return k, pk


def lh_features(args, seed=99, verbose=True):
    '''
    Load pk between ksplit and kmax (small scales) from subvol data if args.splits > 1 
    '''
    if args.splits > 1:
        k, pk = _parse_pk_args(args)        
        
        m_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/analysis/PBC_matrix_f{args.splits}_kmin0.0063dk0.0063/"
        ms = [np.load(m_path + f'M{i}.npy') for i in range(100)]
        M = np.linalg.inv(np.mean(ms, 0))

        if args.nsubs == 1:
            pk = pk[:, :1]
        else:
            np.random.seed(seed)
            pk2 = []
            for i in range(pk.shape[0]): # iterate over all sims  
                pk2j = [] 
                for j in range(pk.shape[1]): # iterate over all hods 
                    idx = np.random.choice(np.arange(args.splits**3), args.nsubs, replace=False)  # randomly pick nsub subvols 
                    if args.meanf : #take mean of all sub-boxes
                        pk2j.append(np.expand_dims(pk[i][j][idx].mean(axis=0), axis=0) @ M)
                    else: 
                        pk2j.append(pk[i][j][idx] @ M)
                        
                pk2.append(pk2j)
            pk = np.array(pk2)
            
    elif args.splits == 1:
        pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
        k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
        pk = np.expand_dims(pk, axis=2) 
        
    print("Loaded power spectrum data with shape : ", pk.shape)
    small_args = {'kmin': args.ksplit, 'kmax': args.kmax, 'offset_amp': args.offset_amp}
    small_args = sbitools.Objectify(small_args)
    return process_pk(small_args, k, pk, verbose)


def pkcond(args, verbose=True, dk=1):
    '''
    loading full-sim pk info between kmin and ksplit (large scale) as conditioning of sbi 
    '''
    
    if dk != 1: #factor which with bin-width for 1Gpc/h is multiplied, default is 1
        pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{args.dk}/' + f'{i:04d}/power.npy') for i in range(2000)])
        k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07-dk{args.dk}/0000/k.npy')
    else: 
        pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
        #pk = pk.reshape((-1, pk.shape[-1])) 
        k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')

    print("Loaded power spectrum conditioning data with shape : ", pk.shape)
    large_args = {'kmax': args.ksplit, 'kmin': args.kmin, 'offset_amp': args.offset_amp}
    large_args = sbitools.Objectify(large_args)
    
    # to standardize the loaded pk with standard scaler
    if args.standardize_cond:
        fname = "scaler_cond.pkl"
        try:
            scaler = sbitools.load_scaler(args.analysis_path, fname=fname)
            pk = sbitools.standardize(pk, scaler=scaler, log_transform=args.logit_cond)[0]
        except Exception as e:
            print("EXCEPTION occured in loading scaler for conditioning", e)
            print("Fitting for the scaler and saving it")
            pk, scaler = sbitools.standardize(pk, log_transform=args.logit_cond)
            with open(args.analysis_path + fname, "wb") as handle:
                pickle.dump(scaler, handle)
                
        
    return process_pk(large_args, k, pk, verbose)


def cosmolh_params():
    #
    cosmo_params = sbitools.quijote_params()[0]
    return cosmo_params


def hod_params(args):
    if  (args.splits == 1): 
        hodps = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/hodp.npy') for i in range(2000)])
    else: 
        hodps = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{}-compensated-pad/zheng07/'.format(args.splits) + f'{i:04d}/hodp.npy') for i in range(2000)])
    
    #nhodp = hodps.shape[-1]
    #hodps_scaled = sbitools.minmax(hodps.reshape(-1, nhodp), log_transform=False)[0]  # shape (#cosmo x nhod, #hod params) 
    hodps_scaled = sbitools.minmax(hodps, log_transform=False)[0]  # shape (#cosmo, nhod, #hod params) 
    
    return hodps, hodps_scaled 


def loader(args, return_k=False):
    """
    Data:
    """
    if args.offset_amp:
        print("offset is currently disabled for hybrid version")
        raise NotImplementedError    

    nsubs = args.nsubs
    if  (args.splits == 1) or args.meanf: nsubs = 1
        
    # load small-scale data (from subvol if more than 1 split) 
    k, features, offset = lh_features(args) # if args.meanf: gets mean over all subboxes 
                                    # features shape: (#cosmo, nhod, 1, #kbin) if args.meanf else (#cosmo, nhod, #subvol, #kbin)
    # load large-scale data for sbi conditioning (from full-sim) 
    k_cond, conditioning, _ = pkcond(args)  # conditioning shape: (#cosmo, nhod, #kbin) 
    params = cosmolh_params()  # cosmo params 
    
    ## add hod params 
    _, hodps = hod_params(args) # shape (#cosmo, nhod, #hod params) 
    hodps = np.tile(hodps[:,:,None,:], (1,1,nsubs,1))  # repeat hodps for each subvol 
    
    # repeat cosmo params nhod*#subvol times 
    params = np.repeat(params, np.prod(features.shape[1:3]), axis=0).reshape(list(features.shape[:3]) + [-1]) 
    conditioning = np.tile(conditioning[:,:,None,:], (1,1,nsubs,1))  # repeat conditioning pk for each subvol 
    
    # params to condition the features in sbi 
    params = np.concatenate([params, hodps, conditioning], axis=-1)
    
    if offset is not None:
        print("offset shape: ", offset.shape)
        params = np.concatenate([params, offset[..., None]], axis=-1)
        print("Params shape after adding offset: ", params.shape)
                    
    if return_k:
        return k, k_cond, features, params
    else:
        return features, params



def folder_path(cfgd, verbose=True):
    cuts = cfgd['datacuts']
    run = cfgd['analysis']
    analysis_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/networks/hybrid/"
    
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