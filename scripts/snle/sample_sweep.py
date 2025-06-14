import sys, time
import os
import argparse
import numpy as np 

sys.path.append('../../src/sbi/')
import sbitools
import loader_pk #, loader_pk_splits, loader_wv, loader_wv_splits

import emcee
import torch

parser = argparse.ArgumentParser(description='Arguments for simulations to run')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--sampler', default='emcee') 
parser.add_argument('--npos', type=int, help='Number of likelihoods to combine')
parser.add_argument('--isim', type=int, help='Simulation number to run')
parser.add_argument('--ihod', type=int, default=0, help='HOD number to run')
parser.add_argument('--summary', type=str, default='pk', help='either of pk or wavelets')
parser.add_argument('--testsims', default=False, action='store_true')
parser.add_argument('--no-testsims', dest='testsims', action='store_false')
parser.add_argument('--cfgfolder', type=str, help='folder of the sweep')
parser.add_argument('--subdata', default=False, action='store_true')
parser.add_argument('--no-subdata', dest='subdata', action='store_false')
parser.add_argument('--ksplit', type=float, default=0.15)
parser.add_argument('--dk', type=int, default=1)
args = parser.parse_args()
print(args)

nposterior = args.npos
ihod = args.ihod

# Setup paths
base_path = "/n/home02/gemzhang/repos/HySBI-galaxy/networks/snle/"
cfg_path = f"{base_path}/{args.cfgfolder}/"
if not os.path.isdir(cfg_path):
    print(f'Configuration folder does not exist at path {cfg_path}.\nCheck cfgfolder argument')
    sys.exit()

# get sweepdict and data
sweepdict = sbitools.setup_sweepdict(cfg_path)
cfg = sweepdict['cfg']

## Parse arguments
if args.testsims:
    inds_test = np.load(f'/n/home02/gemzhang/repos/HySBI-galaxy/analysis/sorted_inds_test-N2000-f0.25-S0.npy')
    isim = inds_test[args.isim]
    mask = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{cfg.hod_model}/mask_ngal2.5E+05to1.0E+06.npy')
    ihod = np.argwhere(mask[isim] == True).flatten()[0]
else:
    isim = args.isim
    
print(f"Sample for LH {isim} hod {ihod}", flush=True)

# if still running
if args.subdata:
    save_path = cfg_path.replace('networks/snle/', 'samples/snle_sub/') + f'ens{nposterior}/{args.sampler}/'
else:
    if args.dk == 1: save_path = cfg_path.replace('networks/snle/', 'samples/snle/') + f'ens{nposterior}/{args.sampler}/'
    else:
        save_path = cfg_path.replace('networks/snle/', f'samples/snle_dk{args.dk}/') + f'ens{nposterior}/{args.sampler}/'

#save_path = cfg_path.replace('networks/snle/', 'samples/snle/')
os.makedirs(save_path, exist_ok=True)
print("samples will be saved at : ", save_path, flush=True)


masks_ngal = np.load(cfg.path + f'mask_ngal{cfg.ngalmin:.1E}to{cfg.ngalmax:.1E}.npy')

if not masks_ngal[isim, ihod]: sys.exit(f"Simulation {isim} hod {ihod} not in ngal range.")
else: idxsim = sum(masks_ngal.flat[:isim*len(masks_ngal[0])+ihod])

print(f"Run analysis for LH {isim} hod {ihod}", flush=True)
if args.summary == 'pk':
    if args.subdata:
        k, pk, _ = loader_pk_splits.lh_features(cfg)
    else:
        #k, pk, _ = loader_pk.lh_features(cfg, dk=args.dk)
        k, pk, _, _ = loader_pk.loader(cfg, return_k=True)
    pk = pk[idxsim]
    # pk = pk[isim, ihod]
    # idx = (k > cfg.kmin) & (k < cfg.kmax)
    # k, pk = k[idx], pk[idx]
    x = pk.reshape(1, -1) 
# elif args.summary == 'wavelets':
#     if args.subdata:
#         wv = loader_wv_splits.lh_features(cfg)
#     else:
#         wv = loader_wv.lh_features(cfg)
#     print("wv shape : ", wv.shape)
#     x = wv[isim, ihod].reshape(1, -1)
#     print("wv x shape : ", x.shape)
    
else:
    print("Loader could not be determined. Exiting")
    sys.exit()

if sweepdict['scaler'] is not None:
    x = sbitools.standardize(x, scaler=sweepdict['scaler'], log_transform=sweepdict['cfg'].logit)[0]
print("Data shape : ", x.shape)

# get log prob
hod_params = loader_pk.hod_params(cfg, masks_ngal)
hod_params = sbitools.minmax(hod_params.reshape((-1, hod_params.shape[-1])), log_transform=False)[0]
params = sbitools.quijote_params()[0]
params = np.repeat(params, masks_ngal.sum(axis=1), axis=0)
if not hasattr(cfg, 'cp_only') or not cfg.cp_only: params = np.hstack((params, hod_params))

prior = sbitools.sbi_prior(params, offset=0., round=False)
sweepid = sweepdict['sweepid']    
posteriors = []
for j in range(nposterior):
    name = sweepdict['names'][j]
    model_path = f"{sweepdict['cfg'].analysis_path}/{sweepid}/{name}/"
    posteriors.append(sbitools.load_posterior(model_path))


def log_prob(theta, x):
    batch = theta.shape[0]
    x = torch.from_numpy(np.array([x]*batch).astype(np.float32).reshape(batch, x.shape[-1]))
    theta = torch.from_numpy(theta.astype(np.float32))
    weights = 1/nposterior
    logweights = np.log(weights)
    lps = np.stack([logweights + p.potential_fn.likelihood_estimator.log_prob(x, theta).detach() for p in posteriors], axis=0)
    lp = torch.logsumexp(torch.from_numpy(lps), dim=0).detach().numpy()
    lp += prior.log_prob(theta).detach().numpy()
    return lp


def log_prior(theta): 
    return prior.log_prob(theta).detach().numpy()

def log_like(theta, x): 
    batch = theta.shape[0]
    x = torch.from_numpy(np.array([x]*batch).astype(np.float32).reshape(batch, x.shape[-1]))
    theta = torch.from_numpy(theta.astype(np.float32))
    weights = 1/nposterior
    logweights = np.log(weights)
    lps = np.stack([logweights + p.potential_fn.likelihood_estimator.log_prob(x, theta).detach() for p in posteriors], axis=0)
    lp = torch.logsumexp(torch.from_numpy(lps), dim=0).detach().numpy()
    
    return lp 

if args.sampler == 'emcee': 
    nsteps, nwalkers, ndim = 40000, 24, len(params[0])
    burn_in, thin = nsteps//10, 10
elif args.sampler == 'pocomc': 
    nwalkers, ndim = 5000, 10

# Initialize and sample
np.random.seed(args.seed)
hod0 = np.clip(params[idxsim]*np.random.default_rng(args.seed).normal(1, 0.02, size=(nwalkers, params.shape[-1])), params.min(0)*1.01, params.max(0)*0.99)[:, 5:]
theta0 = np.stack([np.concatenate((prior.sample()[:5],hod0[i]))  for i in range(nwalkers)])
#theta0 = np.clip(params[idxsim]*np.random.default_rng(args.seed).normal(1, 0.1, size=(nwalkers, params.shape[-1])), params.min(0), params.max(0))
print("theta0 shape : ",  theta0.shape, flush=True)
print(f"Log prob at initialization : ", log_prob(theta0[0:4], x), flush=True)


print('sample it', flush=True)
if args.sampler == 'emcee': 
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, vectorize=True, args=(x,))
    
    start = time.time()
    sampler.run_mcmc(theta0, nsteps + burn_in, progress=True)
    print("Time taken : ", time.time()-start, flush=True)
    samples = sampler.get_chain(flat=False, discard=burn_in, thin=thin)
    
    
np.save(f"{save_path}/LH{isim}hod{ihod}_prinit", samples)
    
    