import numpy as np
import sys, time 
from scipy.optimize import minimize
from scipy.stats import norm, uniform
import os, argparse

from jax import grad, jit, device_put, random
import jax.numpy as jnp
import jax.scipy as jscipy 

parser = argparse.ArgumentParser(description='Process arguments for bias fitting.')
parser.add_argument('--id0', type=int, default=0, help='first quijote sim')
parser.add_argument('--id1', type=int, default=1, help='last quijote sim')
parser.add_argument('--simtype', type=str, default='LHC', choices=['LHC', 'fiducial'], help='Type of simulations')
parser.add_argument('--ninit', type=int, default=10, help='number of initial samples for each fitting')
parser.add_argument('--method', type=str, default='BFGS', help='minimization method')
parser.add_argument('--seed', type=int, default=0, help='random seed')
parser.add_argument('--load_dir', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF-compensated/zheng07/', help='directory to load data from')
parser.add_argument('--kmin', type=float, default=0.007, help='minimum k of pk to take for fitting')
parser.add_argument('--kmax', type=float, default=0.2, help='maximum k of pk to take for fitting')
parser.add_argument('--rewrite', action='store_true', help='rewrite existing files')
parser.add_argument('--suffix', type=str, default='', help='suffix for saved files')
args = parser.parse_args()

def set_seed(seed: int = 0) -> None:
    '''
    set seed so that results are fully reproducible 
    '''
    np.random.seed(seed)
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed: {seed}") 


def compute_pk_jax(coeffs, k, t): 
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs.T
    
    # if single coeff array with single p_term  
    if len(jnp.shape(coeffs)) == 1: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs 
    
        return b1**2.*t[0]+b1*b2*t[1]+b2**2.*t[2]+b1*bG2*t[3]+b1*bGamma3*t[4]+bG2**2.*t[5] \
            +b2*bG2*t[6]+cs*t[7]+Pshot+4e4*a0*k**2.
    # if many sets of coeffs, sharing the same p_term (t) 
    else: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs.T
    
        return jnp.outer(b1**2.,t[0])+jnp.outer(b1*b2, t[1])+jnp.outer(b2**2.,t[2]) \
            +jnp.outer(b1*bG2,t[3])+jnp.outer(b1*bGamma3,t[4])+jnp.outer(bG2**2.,t[5]) \
            +jnp.outer(b2*bG2,t[6])+jnp.outer(cs,t[7])+Pshot[:, None] \
            +4e4*jnp.outer(a0,k**2.)
    

def bias_prior_jax(b, nbar): 
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = device_put(b) 
    
    lpr += jscipy.stats.uniform.logpdf(b1, 0, 6)
    lpr += jscipy.stats.norm.logpdf(b2, loc=0., scale=2.)
    lpr += jscipy.stats.norm.logpdf(bG2, loc=0., scale=2.)
    lpr += jscipy.stats.norm.logpdf(bGamma3, loc=0., scale=2.)
    lpr += jscipy.stats.norm.logpdf(cs, loc=0, scale=30)
    if nbar is None: lpr += jscipy.stats.uniform.logpdf(Pshot, loc=0, scale=30000)
    else: lpr += jscipy.stats.norm.logpdf(Pshot, loc=1/nbar, scale=0.2/nbar)
    lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=4)
    
    return lpr

def log_prob_like_minimize_jax(biases, cov, k_obs, p_obs, k_theory, p_term, nbar): 
    p_theory = compute_pk_jax(biases, k_theory, p_term)
    p_theory = jnp.interp(k_obs, k_theory, p_theory)
    
    lp = jnp.sum((p_theory - p_obs)**2/cov)/2 - bias_prior_jax(biases, nbar=nbar)
    return lp

def bias_prior_sample(n, b1_fid=None, nbar=None):
    if b1_fid is None: 
        b1 = uniform(1, 4).rvs((n,1))
    else: b1 = b1_fid[:n]
    b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
    bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
    bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))
    cs = norm(loc=0, scale=30).rvs((n,1))
    if nbar is None: Pshot = uniform(0, 30000).rvs((n,1))
    else: Pshot = norm(1/nbar, 0.2/nbar).rvs((n,1))
    a0 = norm(loc=0, scale=4).rvs((n,1))
    
    return np.hstack((b1, b2, bG2, bGamma3, cs, Pshot, a0))


llikemin_jit = jit(log_prob_like_minimize_jax)
llikemin_grad = jit(grad(log_prob_like_minimize_jax)) 


set_seed(args.seed)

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

nkmodes = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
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

# loop over simulations 
for isim in range(args.id0, args.id1):
    if args.simtype == 'LHC' and isim not in valid_inds:
        print(f"Sim {isim} theory terms are nan. Skipping...", flush=True)
        continue
    
    if os.path.exists(f'{args.load_dir}/{isim:04d}/bias_fits{args.suffix}.npy') and not args.rewrite: 
        print(f"Sim {isim} already exists. Skipping...", flush=True)
        continue
    else:
        print(f"Working on sim {isim}...", flush=True)
        p_obs = np.load(f'{args.load_dir}/{isim:04d}/power.npy')[:, bool_filter]
        nbars = np.load(f'{args.load_dir}/{isim:04d}/gals.npy')[:, 0]/1e9
        if args.simtype == 'LHC': p_term = device_put(p_terms[isim])

        fits_sim, llks_sim = [], []
        for ihod in range(len(nbars)): 
            pobs = device_put(p_obs[ihod])
            if args.simtype == 'LHC': cov = device_put(2*pobs**2/nkmodes) 

            # sample from prior 
            inits = bias_prior_sample(args.ninit, nbar=nbars[ihod])
            
            llks, fits = [], []
            # do multiple fits with diff initializations 
            for binit in inits: 
                res = minimize(llikemin_jit, 
                                binit, 
                                args=(cov, k_obs, pobs, k_theory, p_term, None), #nbars[ihod]), 
                                jac=llikemin_grad, 
                                method=args.method)
                fits.append(res.x)
                llks.append(llikemin_jit(res.x, cov, k_obs, pobs, k_theory, p_term, None)) #nbars[ihod]

            # sort fits and llks by llks
            sorted_inds = np.argsort(llks)
            fits_sim.append(np.array(fits)[sorted_inds]) 
            llks_sim.append(np.array(llks)[sorted_inds]) 

        np.save(f'{args.load_dir}/{isim:04d}/bias_fits{args.suffix}.npy', fits_sim)
        np.save(f'{args.load_dir}/{isim:04d}/biasfit_llks{args.suffix}.npy', llks_sim)
