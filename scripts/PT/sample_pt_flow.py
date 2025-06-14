import numpy as np
import sys, os, time, argparse
import torch 
from torch import nn 
import arviz as az
from sbi.utils.posterior_ensemble import NeuralPosteriorEnsemble

from scipy.stats import norm, uniform
from scipy.special import logsumexp

sys.path.append('/n/home02/gemzhang/repos/HySBI-galaxy/src/sbi/')
import sbitools

sys.path.append('/n/home02/gemzhang/repos/HySBI-galaxy/src/')
from bias_hod import loader
from utils import BoltzNet, HMC
#from pt import * 
import pt, pt_rsd 

import emcee 
from scipy.interpolate import InterpolatedUnivariateSpline
    
parser = argparse.ArgumentParser(description='Process arguments for sampling pt results with flow prior.')
parser.add_argument('--sampler', default='emcee') 
parser.add_argument('--itest', type=int, help='Simulation number to run')
parser.add_argument('--ell', type=int, default=4, help='ell value for multipole')
parser.add_argument('--nhid', type=int, default=1000, help='hidden dimension in emulator')
parser.add_argument('--kmin', type=float, default=0.007, help='k lowerbound')
parser.add_argument('--kmax', type=float, default=0.2, help='k upperbound')
parser.add_argument('--pktype', type=str, default='real', choices=['real', 'rsd'], help='Pk type to use')
parser.add_argument('--fix_cosmo', action='store_true', help='Fix cosmological parameters to true values')
parser.add_argument('--fix_hod', action='store_true', help='Fix hod parameters to true values')
parser.add_argument('--biasprior_folder', type=str, help='folder of the bias prior sweep', default='/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/bias_nocounter_hodpcp/fieldpk_real/FoF-zheng07-ngal2.5E+05to1.0E+06-snpe/')
args = parser.parse_args()
    
if args.sampler not in ['emcee']:
    print(f'{args.sampler} sampler not supported.')
    raise NotImplementedError 
            
sbitools.set_seed(0)

hod_cond = True if 'hodp' in args.biasprior_folder else False
cosmo_cond = True if 'cp' in args.biasprior_folder else False

nbias = 7 if args.pktype == 'real' else 11 
dim_biasprior = 4 if 'nocounter' in args.biasprior_folder else nbias 

device = 'cuda' if torch.cuda.is_available() else 'cpu'  

if 'zheng_velab' in args.biasprior_folder: hod_model = 'zheng07_velab'
elif 'zheng07_ab' in args.biasprior_folder: hod_model = 'zheng07_ab'
elif 'zheng07': hod_model = 'zheng07'
else: Exception('HOD model not recognized in bias prior path')

inds_test = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/sorted_inds_test-N2000-f0.25-S0.npy')
isim = inds_test[args.itest]
mask = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/mask_ngal2.5E+05to1.0E+06.npy')
ihod = np.argwhere(mask[isim] == True).flatten()[0]

print('isim, ihod : ', isim, ihod, flush=True)

pt_obj = pt.pt(args.kmin, args.kmax) if args.pktype == 'real' else pt_rsd.pt(args.kmin, args.kmax)

if isim not in pt_obj.valid_indices(): 
    print(f'There is no valid theory Pk terms for the input isim') 
    raise 

flow_cond = 'cp' if cosmo_cond else ''
flow_cond += 'hodp' if hod_cond else '' 
save_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/samples/pt-flow/{hod_model}/{args.pktype}/ell{args.ell}-kmax{args.kmax}-kmin{args.kmin}/{args.sampler}/flowprior_"
save_path += 'nocounter_' if 'nocounter' in args.biasprior_folder else ''
save_path += f'{flow_cond}/'
os.makedirs(save_path, exist_ok=True)
print("samples will be saved at : ", save_path, flush=True)

hodp_true = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/{isim:04d}/hodp.npy')[ihod]
nbar = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/{isim:04d}/gals.npy')[ihod, 0]/1e9
kq_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/0000/k.npy')
if args.pktype == 'real':
    pq_obs_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/' + f'{isim:04d}/power.npy')[ihod]
else: 
    pq_obs_full = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/' + f'{isim:04d}/power_ell.npy')[ihod]
nkmodes_full = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
k_quijote = kq_full[(kq_full<args.kmax)*(kq_full>args.kmin)]
pq_obs = pq_obs_full[(kq_full<args.kmax)*(kq_full>args.kmin)].T 
nkmodes = nkmodes_full[(kq_full<args.kmax)*(kq_full>args.kmin)]

hodp = hodp_true if args.fix_hod else None

path_models = f'/n/home02/gemzhang/repos/HySBI-galaxy/networks/emulators/{args.pktype}/bs40_nhid{args.nhid}/k001to255/'
k_emulator = np.load(path_models + 'k_emulators.npy')

cosmo_params, cosmonames = sbitools.quijote_params()
cp_min, cp_max = cosmo_params.min(0), cosmo_params.max(0)
cp_true = cosmo_params[isim]

cov = np.diag(2*pq_obs**2/nkmodes) if args.pktype == 'real' else pt_rsd.cov_rsd(pq_obs, nkmodes)
cov_inv = np.linalg.inv(cov)

nposterior = 10
path_biasprior = args.biasprior_folder #'/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/bias_nocounter_hodp/fieldpk_real/FoF-zheng07-ngal2.5E+05to1.0E+06/'
sweepdict_bias = sbitools.setup_sweepdict(path_biasprior)
print(sweepdict_bias)
scaler_bias_hodp = sbitools.load_scaler(path_biasprior, fname='scaler_hodp.pkl')
print('scaler min, scale for bias prior hod params : ', scaler_bias_hodp.min_, scaler_bias_hodp.scale_)
if hodp is not None: hodp = scaler_bias_hodp.transform(hodp.reshape(1, -1)).flatten()
print('hodp: ', hodp)
ensemble_bias = sbitools.load_ensembleposterior(path_biasprior, n=nposterior)
posteriors_bias = sbitools.load_posteriors(path_biasprior, n=nposterior)

fname = f'biases_pk_{args.pktype}_partial'
_, _, biases = loader(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/hods_cm/FoF/{hod_model}/', 
                simtype='LHC', ngal_bounds=(2.5e5, 1e6), field_bias=True, 
                filename=fname, suffix='', reload=True, save=False)
print('biases shape : ', biases.shape, flush=True)
bias_trainmin = sbitools.standardize(np.min(biases[:, :dim_biasprior], axis=0), scaler=sweepdict_bias['scaler'], log_transform=False)[0]
bias_trainmax = sbitools.standardize(np.max(biases[:, :dim_biasprior], axis=0), scaler=sweepdict_bias['scaler'], log_transform=False)[0]
bias_trainprior = sbitools.sbi_prior(np.array([bias_trainmin, bias_trainmax]), offset=0, round=False)


def log_prior(theta, prior, hodprior=None, hodp=None, nbar=None):
    '''
    total prior: flat prior on cosmo+hod params and physical bias priors 
    '''
    cp, biasp = theta[:, :5], theta[:, -nbias:] #prior.sample((len(theta),)).detach().numpy(), theta[:, -nbias:]
    lpr = prior.log_prob(torch.from_numpy(theta[:, :5].astype(np.float32))).detach().numpy()   # make sure cp are in the range of training set 
    if hod_cond: 
        if hodp is None: hodp = theta[:, 5:-nbias]
        else: hodp =np.tile(hodp,(len(cp),1))
        lpr += hodprior.log_prob(torch.from_numpy(hodp.astype(np.float32))).detach().numpy()  # same with hod params

    if 'nocounter' in args.biasprior_folder: 
        # prior on stochastic/counter parameters
        lpr += pt.bias_prior(biasp.T, nbar=nbar, partial=True) if args.pktype == 'real' else pt_rsd.bias_prior(biasp.T, nbar=nbar, partial=True)   # prior on stochastic terms from PT 
    
    biasp = biasp[:, :dim_biasprior]    # discard the stochastic terms from bias list if they are not in flow prior 

    biasp,_ = sbitools.standardize(biasp, scaler=sweepdict_bias['scaler'], log_transform=False) 
    biasp = torch.from_numpy(biasp.astype(np.float32))
    lpr += bias_trainprior.log_prob(biasp).detach().numpy()

    if cosmo_cond and hod_cond: cphodp = torch.from_numpy(np.concatenate([cp, hodp], axis=-1).astype(np.float32))
    elif cosmo_cond: cphodp = torch.from_numpy(cp.astype(np.float32))
    elif hod_cond: cphodp = torch.from_numpy(hodp.astype(np.float32))
    #lk = np.array([ensemble_bias.log_prob(biasp[i], cphodp[i], norm_posterior=False).detach().numpy() for i in range(len(biasp))]).flatten()
    weights = 1/nposterior
    logweights = np.log(weights)
    lks = np.stack([logweights + p.potential_fn.posterior_estimator.log_prob(biasp, cphodp).detach() for p in posteriors_bias], axis=0)
    lk = logsumexp(lks, axis=0)  # add over posteriors
    lpr += lk

    # lpr += prior_bias.log_prob(biasp).detach().numpy()
    
    return lpr 


def log_prior_truecp(theta, hodprior, hodp=None, nbar=None):
    '''
    total prior: flat prior on cosmo+hod params and physical bias priors 
    '''
    cp, biasp = np.tile(cp_true, (len(theta),1)), theta[:, -nbias:]
    if hod_cond: 
        if hodp is None: hodp = theta[:, 5:-nbias]
        else: hodp = np.tile(hodp,(len(cp),1))
        lpr = hodprior.log_prob(torch.from_numpy(hodp.astype(np.float32))).detach().numpy()   
    else: lpr = 0
    lpr = prior.log_prob(torch.from_numpy(theta[:,:5].astype(np.float32))).detach().numpy()   # make sure cp are in the range of training set 

    if 'nocounter' in args.biasprior_folder: 
        # prior on stochastic/counter parameters
        lpr += pt.bias_prior(biasp.T, nbar=nbar, partial=True) if args.pktype == 'real' else pt_rsd.bias_prior(biasp.T, nbar=nbar, partial=True)   # prior on stochastic terms from PT 
    
    biasp = biasp[:, :dim_biasprior]    # discard the stochastic terms from bias list if they are not in flow prior 

    biasp,_ = sbitools.standardize(biasp, scaler=sweepdict_bias['scaler'], log_transform=False) 
    lpr += bias_trainprior.log_prob(torch.from_numpy(biasp.astype(np.float32))).detach().numpy()

    biasp = torch.from_numpy(biasp.astype(np.float32))
    if cosmo_cond and hod_cond: cphodp = torch.from_numpy(np.concatenate([cp, hodp], axis=-1).astype(np.float32))
    elif cosmo_cond: cphodp = torch.from_numpy(cp.astype(np.float32))
    elif hod_cond: cphodp = torch.from_numpy(hodp.astype(np.float32))
    #lk = np.array([ensemble_bias.log_prob(biasp[i], cphodp[i], norm_posterior=False).detach().numpy() for i in range(len(biasp))]).flatten()
    weights = 1/nposterior
    logweights = np.log(weights)
    lks = np.stack([logweights + p.potential_fn.posterior_estimator.log_prob(biasp, cphodp).detach() for p in posteriors_bias], axis=0)
    lk = logsumexp(lks, axis=0)  # add over posteriors
    
    lpr += lk

    # lpr += prior_bias.log_prob(biasp).detach().numpy()
    
    return lpr 


def log_prob(theta, k_obs, p_obs, cov_inv, fz_model, models, cpprior, hodprior=None, hodp=None, nbar=None, device='cuda'):    
    if fz_model is not None: fz = fz_model.predict(torch.from_numpy(theta[:, :5].astype(np.float32)).to(device))

    lprior = log_prior_truecp(theta, hodprior=hodprior, hodp=hodp, nbar=nbar) if args.fix_cosmo else log_prior(theta, cpprior, hodprior=hodprior, hodp=hodp, nbar=nbar)
    
    theta = np.concatenate([theta[:, :5], theta[:, -nbias:]], axis=-1)
    lp = pt.log_like(theta, k_obs, p_obs, cov_inv, models, device=device) if args.pktype == 'real' else pt_rsd.log_like(theta, k_obs, p_obs, cov_inv, fz, models, device=device)

    return lprior + lp



prior = sbitools.quijote_prior(offset=0, round=False)

# get hod prior 
hodp_min, hodp_max = [0]*len(hodp_true), [1]*len(hodp_true) #scaler_bias_hodp.data_min_, scaler_bias_hodp.data_max_
hodp_prior = sbitools.sbi_prior(np.array([hodp_min, hodp_max]), offset=0, round=False)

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
    nsteps = 40000
    ndim = 5+nbias if args.fix_hod or not hod_cond else 5+len(hodp_true)+nbias
    nwalkers = ndim*2 
    burn_in, thin = nsteps//10, 5

    #cp0 = np.stack([prior.sample() for i in range(nwalkers)])

    cp0 = np.tile(cp_true, (nwalkers,1))
    hodp_true = scaler_bias_hodp.transform(hodp_true.reshape(1, -1)).flatten()
    hodp0 = np.tile(hodp_true, (nwalkers,1))

    # if hod_cond and cosmo_cond: cond = np.concatenate([cp0, np.repeat([hodp], nwalkers, axis=0)], axis=-1) 
    if hod_cond and cosmo_cond: cond = np.concatenate([cp0, hodp0], axis=-1)
    elif hod_cond and not cosmo_cond: cond = hodp0.copy()
    else: cond = cp0

    print('cond: ', cond, flush=True)

    # intialize parameters into mcmc differently from conditioning the flows 
    #cp0 = np.stack([prior.sample() for i in range(nwalkers)])
    #hodp0 = np.stack([hodp_prior.sample() for i in range(nwalkers)])
    cp0 = np.tile(cp_true, (nwalkers,1))*np.random.uniform(0.9, 1.1, (nwalkers,5))
    hodp0 = np.tile(hodp_true, (nwalkers,1))*np.random.uniform(0.9, 1.1, (nwalkers,len(hodp_true)))

    samps_bias = ensemble_bias.sample((nwalkers,), torch.from_numpy(cond[0:1]).float()).detach().numpy()
    bias0 = sweepdict_bias['scaler'].inverse_transform(samps_bias) 
    
    if 'nocounter' in args.biasprior_folder:
        counter0 = pt.bias_prior_sample(nwalkers, nbar=nbar, partial=True) if args.pktype == 'real' else pt_rsd.bias_prior_sample(nwalkers, nbar=nbar, partial=True)
        bias0 = np.concatenate([bias0, counter0], axis=-1)
    #if not args.fix_hod: hodp0 = hodp_true #np.stack([hodp_prior.sample() for i in range(nwalkers)])
    theta0 = np.concatenate([cp0, bias0], axis=-1) if args.fix_hod or not hod_cond else np.concatenate([cp0, hodp0, bias0], axis=-1)
    
    # add some noise to theta0
    #theta0 += 5e-2*np.random.randn(*theta0.shape)

    if args.pktype == 'real': 
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, vectorize=True, 
                                        args=(k_quijote,pq_obs,cov_inv,fz_model,models,prior,hodp_prior,hodp,nbar,device))

        #theta0 = np.hstack((np.stack([prior.sample() for i in range(nwalkers)]), pt.bias_prior_sample(nwalkers, nbar=nbar)))
    else: 
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, vectorize=True, 
                                        args=(k_quijote,pq_obs.flatten(),cov_inv,fz_model,models,prior,hodp_prior,hodp,nbar,device))
        #theta0 = np.hstack((np.stack([prior.sample() for i in range(nwalkers)]), pt_rsd.bias_prior_sample(nwalkers, nbar=nbar)))

    print("initial sample shape : ", theta0.shape)
    print('initial sample : ', theta0)
    print(f"Log prob at initialization : ", log_prob(theta0,k_quijote,pq_obs.flatten(),cov_inv,fz_model,models,prior,hodp_prior,hodp,nbar,device), flush=True)

    start = time.time()
    sampler.run_mcmc(theta0, nsteps + burn_in, progress=True)
    print("Time taken : ", time.time()-start)
    
    samples = sampler.get_chain(flat=False, discard=burn_in, thin=thin)
    
    infdata = az.convert_to_inference_data(np.swapaxes(samples, 0, 1))
    print(az.summary(infdata))

filename = f'LH{isim}hod{ihod}'
if args.fix_cosmo: filename += '_truecp'
if args.fix_hod: filename += '_truehodp'
np.save(f"{save_path}/{filename}", samples)
