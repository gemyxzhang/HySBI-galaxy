import sys, time
import os
import argparse
import numpy as np 

sys.path.append('../../src/sbi/')
import sbitools
import loader_pk #, loader_pk_splits, loader_wv, loader_wv_splits

import emcee 
import torch
from sbi.utils.posterior_ensemble import NeuralPosteriorEnsemble

parser = argparse.ArgumentParser(description='Arguments for simulations to run')
parser.add_argument('--npos', type=int, default=5, help='Number of likelihoods to combine')
parser.add_argument('--isim', type=int, help='Simulation number to run')
parser.add_argument('--ihod', type=int, default=0, help='hod index')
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
nsamples = 5000
ihod = args.ihod 

## Parse arguments
if args.testsims:
    #testidx = np.load('/mnt/ceph/users/cmodi/HySBI/test-train-splits/test-N2000-f0.15-S0.npy')
    testidx = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/test-N20000-f0.25-S0.npy')
    isim = testidx[args.isim]
else:
    isim = args.isim


# Setup paths
print(f"Sample for sim {isim} LH {args.ihod}", flush=True)
base_path = "/n/home02/gemzhang/repos/HySBI-galaxy/networks/snpe/"
cfg_path = f"{base_path}/{args.cfgfolder}/"
if not os.path.isdir(cfg_path):
    print(f'Configuration folder does not exist at path {cfg_path}.\nCheck cfgfolder argument')
    sys.exit()

# if still running
if args.subdata:
    save_path = cfg_path.replace('networks/snle/', 'samples/snpe_sub/') + f'ens{nposterior}/'
else:
    if args.dk == 1: save_path = cfg_path.replace('networks/snpe/', 'samples/snpe/') + f'ens{nposterior}/'
    else:
        save_path = cfg_path.replace('networks/snpe/', f'samples/snpe_dk{args.dk}/') + f'ens{nposterior}/'
#save_path = cfg_path.replace('networks/snle/', 'samples/snle/')
os.makedirs(save_path, exist_ok=True)
print("samples will be saved at : ", save_path, flush=True)


# get sweepdict and data
sweepdict = sbitools.setup_sweepdict(cfg_path)
cfg = sweepdict['cfg']

masks_ngal = np.load(cfg.path + f'mask_ngal{cfg.ngalmin:.1E}to{cfg.ngalmax:.1E}.npy')

if not masks_ngal[isim, ihod]: sys.exit(f"Simulation {isim} hod {ihod} not in ngal range.")
else: idxsim = sum(masks_ngal.flat[:isim*len(masks_ngal[0])+ihod])

print(f"Run analysis for LH {isim} hod {ihod}", flush=True)
if args.summary == 'pk':
    if args.subdata:
        k, pk, _ = loader_pk_splits.lh_features(cfg)
    else:
        #k, pk, _ = loader_pk.lh_features(cfg, dk=args.dk)
        k, pk, _ = loader_pk.loader(cfg, return_k=True)
    pk = pk[idxsim]
    #idx = (k > cfg.kmin) & (k < cfg.kmax)
    #k, pk = k[idx], pk[idx]
    pk = pk.reshape(1, -1) 
elif args.summary == 'wavelets':
    if args.subdata:
        wv = loader_wv_splits.lh_features(cfg)
    else:
        wv = loader_wv.lh_features(cfg)
    print("wv shape : ", wv.shape)
    x = wv[idxsim].reshape(1, -1)
    print("wv x shape : ", x.shape)
    
else:
    print("Loader could not be determined. Exiting")
    sys.exit()

if sweepdict['scaler'] is not None:
    pk = sbitools.standardize(pk, scaler=sweepdict['scaler'], log_transform=sweepdict['cfg'].logit)[0]
print("Data shape : ", pk.shape)

# get log prob
prior = sbitools.quijote_prior(offset=0., round=False)
sweepid = sweepdict['sweepid']    
posteriors = []
for j in range(nposterior):
    name = sweepdict['names'][j]
    model_path = f"{sweepdict['cfg'].analysis_path}/{sweepid}/{name}/"
    posteriors.append(sbitools.load_posterior(model_path))

posterior = NeuralPosteriorEnsemble(posteriors=posteriors)

if isim != -1:
    samples = posterior.sample((nsamples,), x=torch.from_numpy(pk.astype('float32')), show_progress_bars=False).detach().numpy()
    chain = np.expand_dims(samples, 1)
    np.save(f"{save_path}/LH{isim}sim{ihod}", chain)

else:
    for i, isim in enumerate(testidx):
        if i%50 == 0:
            print(f"Iteration {i} of {len(testidx)}")
        samples = posterior.sample((nsamples,), x=torch.from_numpy(pk.astype('float32'))).detach().numpy()
        chain = np.expand_dims(samples, 1)
        np.save(f"{save_path}/LH{isim}hod{ihod}", chain)
        