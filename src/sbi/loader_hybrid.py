import numpy as np
import sbitools
import pickle

#####
def k_cuts(args, pk, k, verbose=True):
    #if k is None:
    #    k = np.load('/mnt/ceph/users/cmodi/contrastive/data/k-256.npy')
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
    # pk, offset = add_offset(args, pk, verbose=verbose)
    offset = None
    #k cut
    k, pk = k_cuts(args, pk, k, verbose=verbose)

    return k, pk, offset


# def _parse_pk_args(args):
#     try:
#         if args.dk != 1: #factor which with bin-width for 1Gpc/h is multiplied, default is 1
#             pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}-dk{args.dk}.npy")
#             k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}-dk{args.dk}.npy")
#         else:
#             if args.sym:
#                 pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}-sym.npy")
#                 k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}-sym.npy")
#             else:
#                 pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}.npy")
#                 k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}.npy")
#     except Exception as e:
#         print("Exception in _parse_pk_args: ", e)
#         try:
#             if args.sym:
#                 pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}-sym.npy")
#                 k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}-sym.npy")
#             else:
#                 pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}.npy")
#                 k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}.npy")
#         except Exception as e:
#             print("Exception in _parse_pk_args: ", e)
#             pk = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/power_split{args.splits}.npy")
#             k = np.load(f"/mnt/ceph/users/cmodi/Quijote/latin_hypercube_HR/matter/N0256/k_split{args.splits}.npy")
            
#     return k, pk

def _parse_pk_args(args):
    
    pk = np.array([np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
    k = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{args.splits}-compensated/zheng07/0000/k.npy')
    
    return k, pk


def lh_features(args, seed=99, verbose=True):
    if args.splits > 1:
        k, pk = _parse_pk_args(args)        
        if args.nsubs == 1:
            pk = pk[:, :1]
        else:
            np.random.seed(seed)
            pk2 = []
            for i in range(pk.shape[0]): # iterate over all pks  
                pk2j = [] 
                for j in range(pk.shape[1]): 
                    idx = np.random.choice(np.arange(args.splits**3), args.nsubs, replace=False)
                    if args.meanf : #take mean of all sub-boxes
                        pk2j.append(np.expand_dims(pk[i][j][idx].mean(axis=0), axis=0))
                    else: 
                        pk2j.append(pk[i][j][idx])
                        
                pk2.append(pk2j)
            pk = np.array(pk2)
            
    elif args.splits == 1:
        pk = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/' + f'{i:04d}/power.npy') for i in range(2000)])
        k = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/0000/k.npy')
        
    print("Loaded power spectrum data with shape : ", pk.shape)
    small_args = {'kmin': args.ksplit, 'kmax': args.kmax, 'offset_amp': args.offset_amp}
    small_args = sbitools.Objectify(small_args)
    return process_pk(small_args, k, pk, verbose)


def pkcond(args, verbose=True, dk=1):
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
        hodps = np.array([np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-splits{}-compensated/zheng07/'.format(args.splits) + f'{i:04d}/hodp.npy') for i in range(2000)])
    
    nhodp = hodps.shape[-1]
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
        
    k, features, offset = lh_features(args) # if args.meanf: gets mean over all subboxes 
                                    # features shape: (#cosmo, nhod, 1, #kbin) if args.meanf else (#cosmo, nhod, #subvol, #kbin)
    k_cond, conditioning, _ = pkcond(args)  # conditioning shape: (#cosmo, nhod, #kbin) 
    params = cosmolh_params()
    
    ## add hod params 
    _, hodps = hod_params(args) # shape (#cosmo, nhod, #hod params) 
    hodps = np.tile(hodps[:,:,None,:], (1,1,nsubs,1))
    #hodps = np.repeat(hodps, nsubs, axis=0)
    
    params = np.repeat(params, np.prod(features.shape[1:3]), axis=0).reshape(list(features.shape[:3]) + [-1])
    #conditioning = np.repeat(conditioning, nsubs, axis=0)
    conditioning = np.tile(conditioning[:,:,None,:], (1,1,nsubs,1)) 
    
    params = np.concatenate([params, hodps, conditioning], axis=-1)
    #features = features.reshape(np.prod(features.shape[:-1]), features.shape[-1]) 
    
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