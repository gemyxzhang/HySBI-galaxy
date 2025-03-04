import numpy as np
import sys, time 
from scipy.optimize import minimize
from scipy.stats import norm, uniform
import os, argparse

from jax import grad, jit, device_put, random
import jax.numpy as jnp
import jax.scipy as jscipy 

sys.path.append('../src/')
from pt_rsd import compute_pk_rsd, cov_rsd
from utils import set_seed

parser = argparse.ArgumentParser(description='Process arguments for bias fitting.')
parser.add_argument('--partial', action='store_true', help='fit only the counter and stochastic bias terms')
parser.add_argument('--id0', type=int, default=0, help='first quijote sim')
parser.add_argument('--id1', type=int, default=1, help='last quijote sim')
parser.add_argument('--simtype', type=str, default='LHC', choices=['LHC', 'fiducial'], help='Type of simulations')
parser.add_argument('--ninit', type=int, default=10, help='number of initial samples for each fitting')
parser.add_argument('--method', type=str, default='BFGS', help='minimization method')
parser.add_argument('--seed', type=int, default=0, help='random seed')
parser.add_argument('--load_dir', type=str, default='/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/zheng07/', help='directory to load data from')
parser.add_argument('--kmin', type=float, default=0.007, help='minimum k of pk to take for fitting')
parser.add_argument('--kmax', type=float, default=0.2, help='maximum k of pk to take for fitting')
parser.add_argument('--ell', type=int, default=4, help='up to which ell to fit')
parser.add_argument('--rewrite', action='store_true', help='rewrite existing files')
parser.add_argument('--suffix', type=str, default='', help='suffix for saved files')
args = parser.parse_args()

n_target = 1/5e-4 # target number of galaxies per Mpc^3
    

def bias_prior_jax(b, nbar, partial): 
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, b4, cs0, cs2, cs4, Pshot, a0, a2 = device_put(b) 
    
    if not partial: 
        lpr += jscipy.stats.uniform.logpdf(b1, 1, 6)
        lpr += jscipy.stats.norm.logpdf(b2, loc=9., scale=9.)
        lpr += jscipy.stats.norm.logpdf(bG2, loc=-2., scale=2.)
        lpr += jscipy.stats.norm.logpdf(bGamma3, loc=-15., scale=15.)
        # lpr += jscipy.stats.norm.logpdf(b2, loc=0., scale=2.)
        # lpr += jscipy.stats.norm.logpdf(bG2, loc=0., scale=2.)
        # lpr += jscipy.stats.norm.logpdf(bGamma3, loc=0., scale=2.)

    lpr += jscipy.stats.norm.logpdf(cs0, loc=0, scale=30)
    lpr += jscipy.stats.norm.logpdf(cs2, loc=30, scale=30)
    lpr += jscipy.stats.norm.logpdf(cs4, loc=0, scale=30)
    lpr += jscipy.stats.norm.logpdf(b4, loc=500, scale=500)

    if nbar is None: 
        lpr += jscipy.stats.uniform.logpdf(Pshot, loc=0, scale=4)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1)
        lpr += jscipy.stats.norm.logpdf(a2, loc=0, scale=1)
    else: 
        lpr += jscipy.stats.norm.logpdf(Pshot, loc=1/nbar/n_target, scale=0.2/nbar/n_target)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1/nbar/n_target)
        lpr += jscipy.stats.norm.logpdf(a2, loc=0, scale=1/nbar/n_target)
    
    return lpr


def log_prob_like_minimize_jax(biases, cov_inv, k_obs, p_obs, k_theory, p_term, nbar, fz, biases_field): 
    if len(p_obs) < len(k_obs): 
        p_obs = jnp.concatenate(p_obs, axis=-1)

    if biases_field is not None: 
        biases = jnp.concatenate((biases_field, biases), axis=-1)

    pells_theory = compute_pk_rsd(biases, k_theory, p_term, fz)
    pells = [] 
    for i in range(int(len(p_obs)//len(k_obs))): 
        pells.append(jnp.interp(k_obs, k_theory, pells_theory[i]))
    
    pdiff = p_obs - jnp.concatenate(pells, axis=-1)
    lp = 0.5*pdiff @ cov_inv @ pdiff.T - bias_prior_jax(biases, nbar=nbar, partial=biases_field is not None)
    return lp


def bias_prior_sample(n, b1_fid=None, nbar=None, partial=False):
    if not partial:
        if b1_fid is None: 
            b1 = uniform(1, 5).rvs((n,1))
        else: b1 = b1_fid[:n]
        b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
        bG2 = norm(loc=-2., scale=2.).rvs((n,1))
        bGamma3 = norm(loc=-15., scale=15.).rvs((n,1))
        # bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
        # bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))

    if nbar is None: 
        Pshot = uniform(0, 3).rvs((n,1))
        a0 = norm(loc=0, scale=1).rvs((n,1))
        a2 = norm(loc=0, scale=1).rvs((n,1))
    else: 
        Pshot = norm(1/nbar/n_target, 0.2/nbar/n_target).rvs((n,1))
        a0 = norm(loc=0, scale=1/nbar/n_target).rvs((n,1))
        a2 = norm(loc=0, scale=1/nbar/n_target).rvs((n,1))

    c0 = norm(loc=0, scale=30).rvs((n,1))
    c2 = norm(loc=30, scale=30).rvs((n,1))
    c4 = norm(loc=0, scale=30).rvs((n,1))
    b4 = norm(loc=500, scale=500).rvs((n,1))

    if partial: 
        return np.hstack((b4, c0, c2, c4, Pshot, a0, a2))
    else:
        return np.hstack((b1, b2, bG2, bGamma3, b4, c0, c2, c4, Pshot, a0, a2))


llikemin_jit = jit(log_prob_like_minimize_jax)
llikemin_grad = jit(grad(log_prob_like_minimize_jax)) 


set_seed(args.seed, torch_seed=False)

inds_field = [2, 0, 6, 3]

print('Using method:', args.method, flush=True)
print(f'Loading data from {args.load_dir}', flush=True)

# load theory power spectra 
if args.simtype == 'LHC':
    print('Loading LHC theory power spectra terms...', flush=True)
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_rsd_bias_z05.npz')
    k_theory = device_put(dataset['k_arr'])
    p_terms = dataset['emulator_grids'] 
    fzs = dataset['fzs']
    valid_inds = np.arange(len(p_terms))[np.sum(np.isnan(p_terms), axis=(1,2)) == 0]
else:
    print('Loading fiducial theory power spectra terms...', flush=True)
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_rsd_bias_fiducial_z05.npz')
    k_theory = device_put(dataset['k_arr'])
    p_term = device_put(dataset['emulator_grids'][0]) 
    fz = dataset['fzs'][0]

nkmodes = np.load(args.load_dir + '/nmodes.npy')
k_obs_full = device_put(np.load(f'{args.load_dir}/0000/k.npy')) 
bool_filter = (k_obs_full > args.kmin) & (k_obs_full < args.kmax)
nkmodes = nkmodes[bool_filter]
k_obs = k_obs_full[bool_filter] 

# load fiducial covariance matrix
if args.simtype == 'fiducial':
    cov_fid = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/cov_fid_rsd.npz')
    cov_inv = device_put(np.linalg.inv(cov_fid['cov'])) 

    # make sure data k is same as covariance k array 
    assert list(cov_fid['k']) == list(np.load(f'{args.load_dir}/{args.id0:04d}/k.npy')[bool_filter]) 

print(f'Fitting from k = {args.kmin} to {args.kmax}', flush=True) 

b_filename = 'biases_pk_rsd_partial' if args.partial else 'biases_pk_rsd_full' 
if args.ell < 4: b_filename += f'_ell{args.ell}'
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
        p_obs = np.load(f'{args.load_dir}/{isim:04d}/power_ell.npy')[:, bool_filter, :]  # filter k range 
        nbars = np.load(f'{args.load_dir}/{isim:04d}/gals.npy')[:, 0]/1e9
        if args.partial: biases_field = np.load(f'{args.load_dir}/{isim:04d}/biases.npy')[:, inds_field]
        if args.simtype == 'LHC': 
            p_term = device_put(p_terms[isim])
            fz = fzs[isim]

        fits_sim, llks_sim = [], []
        for ihod in range(len(nbars)): 
            pobs = device_put(p_obs[ihod].T)[:args.ell//2 + 1]
            b_field = device_put(biases_field[ihod]) if args.partial else None
            
            if args.simtype == 'LHC': 
                cov = cov_rsd(pobs, nkmodes)
                cov_inv = device_put(np.linalg.inv(cov))

            # sample from prior 
            inits = bias_prior_sample(args.ninit, nbar=nbars[ihod], partial=b_field is not None)
            
            llks, fits = [], []
            # do multiple fits with diff initializations 
            for binit in inits: 
                res = minimize(llikemin_jit, 
                                binit, 
                                args=(cov_inv, k_obs, pobs, k_theory, p_term, nbars[ihod], fz, b_field), 
                                jac=llikemin_grad, 
                                method=args.method)
                fits.append(res.x)
                llks.append(llikemin_jit(res.x, cov_inv, k_obs, pobs, k_theory, p_term, nbars[ihod], fz, b_field))

            # sort fits and llks by llks
            sorted_inds = np.argsort(llks)
            fits_sim.append(np.array(fits)[sorted_inds]) 
            llks_sim.append(np.array(llks)[sorted_inds]) 

        np.save(f'{args.load_dir}/{isim:04d}/{b_filename}{args.suffix}.npy', fits_sim)
        np.save(f'{args.load_dir}/{isim:04d}/llks_{b_filename}{args.suffix}.npy', llks_sim)
