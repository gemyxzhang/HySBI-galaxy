import numpy as np
import sys, os, time, argparse
import torch 
from torch import nn 
import arviz as az

from scipy.stats import norm, uniform

sys.path.append('/n/home02/gemzhang/repos/HySBI-galaxy/src/sbi/')
import sbitools

sys.path.append('/n/home02/gemzhang/repos/HySBI-galaxy/src/')
from utils import BoltzNet, HMC
#from pt import * 
import pt, pt_rsd 

import emcee 
from scipy.interpolate import InterpolatedUnivariateSpline
    
parser = argparse.ArgumentParser(description='Process arguments for sampling pt results.')
parser.add_argument('--sampler', default='emcee') 
parser.add_argument('--hod_model', type=str, default='zheng07', help='HOD model to use')
parser.add_argument('--itest', type=int, help='Simulation number to run')
parser.add_argument('--nhid', type=int, default=1000, help='hidden dimension in emulator')
parser.add_argument('--kmin', type=float, default=0.007, help='k lowerbound')
parser.add_argument('--kmax', type=float, default=0.2, help='k upperbound')
parser.add_argument('--pktype', type=str, default='real', choices=['real', 'rsd'], help='Pk type to use')
parser.add_argument('--ell', type=int, default=4, help='ell value for multipole')
args = parser.parse_args()
    
if args.sampler not in ['emcee']:
    print(f'{args.sampler} sampler not supported.')
    raise NotImplementedError 
            
sbitools.set_seed(0)

nbias = 7 if args.pktype == 'real' else 11 

inds_test = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/sorted_inds_test-N2000-f0.25-S0.npy')
isim = inds_test[args.itest]
mask = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{args.hod_model}/mask_ngal2.5E+05to1.0E+06.npy')
ihod = np.argwhere(mask[isim] == True).flatten()[0]

print('isim, ihod : ', isim, ihod, flush=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'  

pt_obj = pt.pt(args.kmin, args.kmax) if args.pktype == 'real' else pt_rsd.pt(args.kmin, args.kmax)

if isim not in pt_obj.valid_indices(): 
    print(f'There is no valid theory Pk terms for the input isim') 
    raise 

save_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/samples/pt/{args.hod_model}/{args.pktype}/ell{args.ell}-kmax{args.kmax}-kmin{args.kmin}/{args.sampler}"
os.makedirs(save_path, exist_ok=True)
print("samples will be saved at : ", save_path, flush=True)

nbar = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{args.hod_model}/{isim:04d}/gals.npy')[ihod, 0]/1e9
kq_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{args.hod_model}/0000/k.npy')
if args.pktype == 'real':
    pq_obs_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{args.hod_model}/' + f'{isim:04d}/power.npy')[ihod]
else: 
    pq_obs_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{args.hod_model}/' + f'{isim:04d}/power_ell.npy')[ihod]
nkmodes_full = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
k_quijote = kq_full[(kq_full<args.kmax)*(kq_full>args.kmin)]
pq_obs = pq_obs_full[(kq_full<args.kmax)*(kq_full>args.kmin)].T 
nkmodes = nkmodes_full[(kq_full<args.kmax)*(kq_full>args.kmin)]

if args.pktype == 'rsd': pq_obs = pq_obs[:args.ell//2+1]

path_models = f'/n/home02/gemzhang/repos/HySBI-galaxy/networks/emulators/{args.pktype}/bs40_nhid{args.nhid}/k001to255/'
k_emulator = np.load(path_models + 'k_emulators.npy')

cosmo_params, cosmonames = sbitools.quijote_params()
cp_min, cp_max = cosmo_params.min(0), cosmo_params.max(0)

# ptcov_path = f'/n/home02/gemzhang/repos/HySBI-galaxy/analysis/ptcov/kmax{args.kmax}/isim{isim}.npy'
# os.makedirs(os.path.dirname(ptcov_path), exist_ok=True)
# if os.path.exists(ptcov_path):
#     cov = np.load(ptcov_path)
#     print("Cov matrix loaded from : ", ptcov_path, flush=True)
# else: 
#     k_cov, cov = pt_obj.get_cov(isim, data_obs={'p_obs': pq_obs_full, 'k_obs': kq_full, 'nkmodes': nkmodes_full}, sampler='emcee', 
#                             nbar=nbar, nwalkers=15, ndim=7, nsteps=20000, thin=5, burn_in=1000)
#     cov = cov[(k_cov > args.kmin) & (k_cov < args.kmax)]
#     np.save(ptcov_path, cov)

cov = np.diag(2*pq_obs**2/nkmodes) if args.pktype == 'real' else pt_rsd.cov_rsd(pq_obs, nkmodes)
cov_inv = np.linalg.inv(cov)
'''
samples_bias = pt_obj.estimate_bias(isim, {'p_obs': pq_obs_full, 'k_obs': kq_full, 'nkmodes': nkmodes_full}, 
                                    nsteps=20000, nwalkers=20, ndim=7, burn_in=2000, thin=5)

b_estimate = np.mean(samples_bias_flat[np.random.choice(len(samples_bias_flat), 500)], 0)
_, cov_theory = pt_obj.get_cov(isim, b_estimate, data_obs={'k_obs': kq_full, 'nkmodes': nkmodes_full})
'''

prior = sbitools.quijote_prior(offset=0, round=False)

# load NN models
n_models = 8 if args.pktype == 'real' else 36
models = [] 
# load trained emulators for each of the PT terms 
for i in range(n_models): 
    m = BoltzNet(None, d_in=5, d_out=len(k_emulator), nhidden=args.nhid, log_it=False).to(device) 
    m.load_model(path_models + f'term{i}')
    models.append(m) 
    
if args.pktype == 'rsd': 
    fz_model = BoltzNet(None, d_in=5, d_out=1, nhidden=args.nhid, log_it=False).to(device) 
    fz_model.load_model(path_models + 'fz')
else: 
    fz_model = None 
    
if args.sampler == 'emcee': 
    nsteps, ndim = 80000, 5+nbias
    nwalkers = ndim*2 
    burn_in, thin = nsteps//10, 5

    if args.pktype == 'real': 
        sampler = emcee.EnsembleSampler(nwalkers, ndim, pt.log_prob, vectorize=True, 
                                        args=(k_quijote,pq_obs,cov_inv,models,prior,nbar,device))

        theta0 = np.hstack((np.stack([prior.sample() for i in range(nwalkers)]), pt.bias_prior_sample(nwalkers, nbar=nbar)))
    else: 
        sampler = emcee.EnsembleSampler(nwalkers, ndim, pt_rsd.log_prob, vectorize=True, 
                                        args=(k_quijote,pq_obs.flatten(),cov_inv,fz_model,models,prior,nbar,device))
        theta0 = np.hstack((np.stack([prior.sample() for i in range(nwalkers)]), pt_rsd.bias_prior_sample(nwalkers, nbar=nbar)))

    start = time.time()
    sampler.run_mcmc(theta0, nsteps + burn_in, progress=True)
    print("Time taken : ", time.time()-start)
    
    samples = sampler.get_chain(flat=False, discard=burn_in, thin=thin)
    
    infdata = az.convert_to_inference_data(np.swapaxes(samples, 0, 1))
    print(az.summary(infdata))

    
np.save(f"{save_path}/LH{isim}hod{ihod}", samples)