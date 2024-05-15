import numpy as np
import sys, time 
from scipy.optimize import minimize
from scipy.stats import norm, uniform
import os, argparse

from jax import grad, jit, device_put, random
import jax.numpy as jnp
import jax.scipy as jscipy 

sys.path.append('../src/')
from pt import compute_pk
from utils import set_seed


parser = argparse.ArgumentParser(description='Process arguments for bias fitting.')
parser.add_argument('--partial', action='store_true', help='fit only the counter and stochastic bias terms')
parser.add_argument('--id0', type=int, default=0, help='first quijote sim')
parser.add_argument('--id1', type=int, default=1, help='last quijote sim')
parser.add_argument('--simtype', type=str, default='LHC', choices=['LHC', 'fiducial'], help='Type of simulations')
parser.add_argument('--ninit', type=int, default=10, help='number of initial samples for each fitting')
parser.add_argument('--method', type=str, default='BFGS', help='minimization method')
parser.add_argument('--seed', type=int, default=0, help='random seed')
parser.add_argument('--load_dir', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simgbighod/zheng07/', help='directory to load data from')
parser.add_argument('--kmin', type=float, default=0.007, help='minimum k of pk to take for fitting')
parser.add_argument('--kmax', type=float, default=0.2, help='maximum k of pk to take for fitting')
parser.add_argument('--rewrite', action='store_true', help='rewrite existing files')
parser.add_argument('--suffix', type=str, default='', help='suffix for saved files')
args = parser.parse_args()

n_target = 1/5e-4 # target number of galaxies per Mpc^3

def bias_prior_jax(b, nbar, partial): 
    '''
    Args:
    b (List): list of bias parameters
    nbar (float): number density of galaxies
    partial (bool): whether to fit only the EFT terms

    Returns:
    float: log prior probability of bias parameters
    '''
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = device_put(b) 
    
    if not partial: 
        lpr += jscipy.stats.uniform.logpdf(b1, 0, 6)
        lpr += jscipy.stats.norm.logpdf(b2, loc=0., scale=2.)
        lpr += jscipy.stats.norm.logpdf(bG2, loc=0., scale=2.)
        lpr += jscipy.stats.norm.logpdf(bGamma3, loc=0., scale=2.)
    lpr += jscipy.stats.norm.logpdf(cs, loc=0, scale=30)
    if nbar is None: 
        lpr += jscipy.stats.uniform.logpdf(Pshot, loc=0, scale=4)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1)
    else: 
        lpr += jscipy.stats.norm.logpdf(Pshot, loc=1/nbar/n_target, scale=0.2/nbar/n_target)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1/nbar/n_target)
    
    return lpr

def log_prob_like_minimize_jax(biases, cov, k_obs, p_obs, k_theory, p_term, nbar, biases_field): 
    '''
    Args:
    biases (List): list of bias parameters
    cov (Array): covariance matrix of power spectrum
    k_obs (Array): observed k values
    p_obs (Array): observed power spectrum
    k_theory (Array): theory k values
    p_term (Array): theory power spectrum terms
    nbar (float): number density of galaxies
    biases_field (Array): field-level bias parameters

    Returns:
    float: negative log likelihood of bias parameters given data minus log prior probability
    '''
    if biases_field is not None: 
        biases = jnp.concatenate((biases_field, biases), axis=-1)
    p_theory = compute_pk(biases, k_theory, p_term)
    p_theory = jnp.interp(k_obs, k_theory, p_theory)
    
    lp = jnp.sum((p_theory - p_obs)**2/cov)/2 - bias_prior_jax(biases, nbar=nbar, partial=biases_field is not None)
    return lp

def bias_prior_sample(n, b1_fid=None, nbar=None, partial=False):
    '''
    Args:
    n (int): number of samples to draw
    b1_fid (Array): fiducial b1 values; default is None
    nbar (float): number density of galaxies; default is None
    partial (bool): whether to fit only the EFT terms; default is False

    Returns:
    Array: samples from prior distribution
    '''
    if not partial:
        if b1_fid is None: 
            b1 = uniform(1, 4).rvs((n,1))
        else: b1 = b1_fid[:n]
        b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
        bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
        bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))
    cs = norm(loc=0, scale=30).rvs((n,1))
    if nbar is None: 
        Pshot = uniform(0, 3).rvs((n,1))
        a0 = norm(loc=0, scale=1).rvs((n,1))
    else: 
        Pshot = norm(1/nbar/n_target, 0.2/nbar/n_target).rvs((n,1))
        a0 = norm(loc=0, scale=1/nbar/n_target).rvs((n,1))
    
    if partial: return np.hstack((cs, Pshot, a0))
    else: return np.hstack((b1, b2, bG2, bGamma3, cs, Pshot, a0))


llikemin_jit = jit(log_prob_like_minimize_jax)
llikemin_grad = jit(grad(log_prob_like_minimize_jax)) 


set_seed(args.seed, torch_seed=False)

inds_field = [2, 0, 6, 3]

print('Using method:', args.method, flush=True)

print(f'Loading data from {args.load_dir}', flush=True)

# load theory power spectra 
if args.simtype == 'LHC':
    print('Loading LHC theory power spectra terms...', flush=True)
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_real_bias_z05.npz')
    k_theory = device_put(dataset['k_arr'])
    p_terms = dataset['emulator_grids'] 
    valid_inds = np.arange(len(p_terms))[np.sum(np.isnan(p_terms), axis=(1,2)) == 0]
else:
    print('Loading fiducial theory power spectra terms...', flush=True)
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_real_bias_fiducial_z05.npz')
    k_theory = device_put(dataset['k_arr'])
    p_term = device_put(dataset['emulator_grids'][0]) 

nkmodes = np.load(args.load_dir + '/nmodes.npy')
k_obs_full = device_put(np.load(f'{args.load_dir}/0000/k.npy')) 
bool_filter = (k_obs_full > args.kmin) & (k_obs_full < args.kmax)
nkmodes = nkmodes[bool_filter]
k_obs = k_obs_full[bool_filter] 

# load fiducial covariance matrix
if args.simtype == 'fiducial':
    cov_fid = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/cov_fid.npz')
    cov = device_put(cov_fid['cov'].diagonal()) 

    # make sure data k is same as covariance k array 
    assert list(cov_fid['k']) == list(np.load(f'{args.load_dir}/{args.id0:04d}/k.npy')[bool_filter]) 

print(f'Fitting from k = {args.kmin} to {args.kmax}', flush=True) 

b_filename = 'biases_pk_real_partial' if args.partial else 'biases_pk_real_full' 

# loop over simulations 
for isim in range(args.id0, args.id1):
    if args.simtype == 'LHC' and isim not in valid_inds:
        print(f"Sim {isim} theory terms are nan. Skipping...", flush=True)
        continue
    
    if os.path.exists(f'{args.load_dir}/{isim:04d}/{b_filename}{args.suffix}.npy') and not args.rewrite: 
        print(f"Sim {isim} already exists. Skipping...", flush=True)
        continue
    else:
        print(f"Working on sim {isim}...", flush=True)
        p_obs = np.load(f'{args.load_dir}/{isim:04d}/power.npy')[:, bool_filter]
        nbars = np.load(f'{args.load_dir}/{isim:04d}/gals.npy')[:, 0]/1e9
        if args.partial: biases_field = np.load(f'{args.load_dir}/{isim:04d}/biases.npy')[:, inds_field]
        if args.simtype == 'LHC': p_term = device_put(p_terms[isim])

        fits_sim, llks_sim = [], []
        for ihod in range(len(nbars)): 
            pobs = device_put(p_obs[ihod])
            b_field = device_put(biases_field[ihod]) if args.partial else None
            if args.simtype == 'LHC': cov = device_put(2*pobs**2/nkmodes) 

            # sample from prior 
            inits = bias_prior_sample(args.ninit, nbar=nbars[ihod], partial=b_field is not None)
            
            llks, fits = [], []
            # do multiple fits with diff initializations 
            for binit in inits: 
                res = minimize(llikemin_jit, 
                                binit, 
                                args=(cov, k_obs, pobs, k_theory, p_term, nbars[ihod], b_field), 
                                jac=llikemin_grad, 
                                method=args.method)
                fits.append(res.x)
                llks.append(llikemin_jit(res.x, cov, k_obs, pobs, k_theory, p_term, nbars[ihod], b_field))

            # sort fits and llks by llks
            sorted_inds = np.argsort(llks)
            fits_sim.append(np.array(fits)[sorted_inds]) 
            llks_sim.append(np.array(llks)[sorted_inds]) 

        np.save(f'{args.load_dir}/{isim:04d}/{b_filename}{args.suffix}.npy', fits_sim)
        np.save(f'{args.load_dir}/{isim:04d}/llks_{b_filename}{args.suffix}.npy', llks_sim)
