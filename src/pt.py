import numpy as np
import sys, os, time 
import torch 
from torch import nn 
import arviz as az
from tqdm import trange

from scipy.optimize import minimize
from scipy.stats import norm, uniform

from jax import grad, jit, device_put, random
import jax.numpy as jnp
import jax.scipy as jscipy 

from utils import BoltzNet, HMC

import pocomc as pc
import emcee 
from scipy.interpolate import InterpolatedUnivariateSpline


pshot_norm = 1/(5e-4) # 1/target nbar

def compute_pk(coeffs, k, t): 
    if np.shape(coeffs)[-1] != 7: 
        print(f'requires 7 bias parameters but only {np.shape(coeffs)[-1]} are given.')
        raise ValueError
        
    # if single coeff array with single p_term  
    if len(np.shape(coeffs)) == 1: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs 
    
        return b1**2.*t[0]+b1*b2*t[1]+b2**2.*t[2]+b1*bG2*t[3]+b1*bGamma3*t[4]+bG2**2.*t[5] \
            +b2*bG2*t[6]+cs*t[7]+pshot_norm*Pshot+4.*pshot_norm*a0*k**2.
    
    # if many sets of coeffs, each set with its own p_term (t) or 
    # if many sets of coeffs, sharing the same p_term (t) 
    elif len(np.shape(t)) > 2: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs.T
    
        return b1[:,None]**2.*t[0]+(b1*b2)[:,None]*t[1]+b2[:,None]**2.*t[2] \
            +(b1*bG2)[:,None]*t[3]+(b1*bGamma3)[:,None]*t[4]+bG2[:,None]**2.*t[5] \
            +(b2*bG2)[:,None]*t[6]+cs[:,None]*t[7]+pshot_norm*Pshot[:, None] \
            +4.*pshot_norm*a0[:,None]*k**2.


def bias_prior_sample(n, b1_fid=None, nbar=None, partial=False):
    '''
    Args:
    n : int, number of samples to draw
    b1_fid : float, fiducial value of b1; if None, draw from uniform(1, 3)
    nbar : float, number density of galaxies; if None, draw from uniform(0, 20000)

    Returns:
    biases : np.array, shape (n, 7), samples of bias parameters
    '''
    if not partial: 
        if b1_fid is None: 
            #b1 = uniform(1, 5).rvs((n,1))
            b1 = uniform(0, 4).rvs((n,1))
        else: b1 = b1_fid[:n]
        #b2 = norm(loc=0, scale=1).rvs((n,1))
        #b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
        #bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
        b2, bG2 = norm(loc=0, scale=1.).rvs((n,1)), norm(loc=0, scale=1.).rvs((n,1))
        #bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))
        #bG2 = norm(loc=-2, scale=2).rvs((n,1))
        bGamma3 = norm(loc=-1, scale=4).rvs((n,1))

    if nbar is None: 
        Pshot = uniform(0, 5).rvs((n,1))
        a0 = norm(loc=0, scale=1).rvs((n,1))
    else: 
        Pshot = norm(1/nbar/pshot_norm, 0.2/nbar/pshot_norm).rvs((n,1))
        a0 = norm(loc=0, scale=1/nbar/pshot_norm).rvs((n,1))

    cs = norm(loc=0, scale=30).rvs((n,1))

    if partial: return np.hstack((cs, Pshot, a0))
    else: return np.hstack((b1, b2, bG2, bGamma3, cs, Pshot, a0))

def bias_prior(b, nbar=None, partial=False): 
    '''
    Calculate the log-prior for a given set of bias parameters.
    
    Parameters:
    b (tuple): A tuple containing the bias parameters (b1, b2, bG2, bGamma3, cs, Pshot, a0).
    nbar (float, optional): Number density of objects. If None, a uniform prior is used for Pshot and a0.
    partial (bool, optional): If True, only stochastic param priors are applied.
    
    Returns:
    float: The log-prior value for the given bias parameters.
    '''
    
    lpr = 0
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = b 

    if not partial: 
        #lpr += uniform(1, 5).logpdf(b1)
        lpr += uniform(0, 4).logpdf(b1)
        lpr += norm(loc=0, scale=3.).logpdf(b2)
        lpr += norm(loc=0, scale=3.).logpdf(bG2)
        #lpr += norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).logpdf(b2)
        #lpr += norm(loc=-2./7.*(b1-1), scale=1.).logpdf(bG2)
        #lpr += norm(loc=0, scale=1.).rvs() + norm(loc=0, scale=1.).rvs()
        #lpr += norm(loc=23.*(b1-1.)/42., scale=1.).logpdf(bGamma3)
        #lpr += norm(loc=-2, scale=2).logpdf(bG2)
        lpr += norm(loc=-1, scale=4).logpdf(bGamma3)

    lpr += norm(loc=0, scale=30).logpdf(cs)

    if nbar is None: 
        lpr += uniform(0, 5).logpdf(Pshot)
        lpr += norm(loc=0, scale=1).logpdf(a0)
    else: 
        lpr += norm(1/nbar/pshot_norm, 0.2/nbar/pshot_norm).logpdf(Pshot)
        lpr += norm(loc=0, scale=1/nbar/pshot_norm).logpdf(a0)
    
    return lpr


def bias_like(biases, p_terms, k, k_obs, n_modes, p_obs): 
    p_pred = compute_pk(biases, k, p_terms)

    p_preds = [] 
    for p in p_pred: 
        temp = InterpolatedUnivariateSpline(k, p)
        p_preds.append(temp(k_obs))

    lp = -1/4*np.sum((np.array(p_preds) - p_obs)**2*n_modes/p_obs**2, axis=1) 
        
    return lp 


def log_prob_bias(biases, p_terms, k, k_obs, n_modes, p_obs, nbar=None):
    lpr = bias_prior(biases.T, nbar=nbar)
    lp = bias_like(biases, p_terms, k, k_obs, n_modes, p_obs)
        
    return lp + lpr 


def log_prior(theta, prior, nbar=None): 
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32))
    
    lprior = prior.log_prob(cosmop).detach().numpy()
    
    lprior += bias_prior(biasp.T, nbar=nbar)
    
    return lprior


def log_like(theta, k_obs, p_obs, cov_inv, models, device='cuda'): 
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32)).to(device)
    
    terms = [] 
    for m in models: 
        m_fn = m.interp(cosmop)
        terms.append(np.array([f(k_obs) for f in m_fn])) 

    p_pred = compute_pk(biasp, k_obs, terms)

    pdiff = p_obs - p_pred
    lp = -1/2*(pdiff @ cov_inv @ pdiff.T).diagonal()
    #lp = -0.5*np.sum((p_pred - p_obs)**2/cov, axis=-1)
        
    return lp 


def log_prob(theta, k_obs, p_obs, cov_inv, models, prior, nbar=None, device='cuda'):    
    lprior = log_prior(theta, prior, nbar=nbar)
    
    lp = log_like(theta, k_obs, p_obs, cov_inv, models, device=device)

    return lp + lprior 


# jaxified functions 

def bias_prior_jax(b, nbar): 
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = device_put(b) 
    
    lpr += jscipy.stats.uniform.logpdf(b1, 1, 3)
    lpr += jscipy.stats.norm.logpdf(b2, loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.)
    lpr += jscipy.stats.norm.logpdf(bG2, loc=-2./7.*(b1-1), scale=1.)
    lpr += jscipy.stats.norm.logpdf(bGamma3, loc=23.*(b1-1.)/42., scale=1.)
    lpr += jscipy.stats.norm.logpdf(cs, loc=0, scale=30)
    if nbar is None: 
        lpr += jscipy.stats.uniform.logpdf(Pshot, loc=0, scale=5)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1)
    else: 
        lpr += jscipy.stats.norm.logpdf(Pshot, loc=1/nbar/pshot_norm, scale=0.2/nbar/pshot_norm)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1/nbar/pshot_norm)
    
    return lpr



def log_prob_like_minimize_jax(biases, cov, k_obs, p_obs, k_theory, p_term, nbar): 
    p_theory = compute_pk(biases, k_theory, p_term)
    p_theory = jnp.interp(k_obs, k_theory, p_theory)
    
    lp = jnp.sum((p_theory - p_obs)**2/cov)/2 - bias_prior_jax(biases, nbar=nbar)
    return lp


lp_jit = jit(log_prob_like_minimize_jax)
lp_grad = jit(grad(log_prob_like_minimize_jax)) 


class pt: 
    def __init__(self, kmin, kmax): 
        self.kmin, self.kmax = kmin, kmax 
        
        #kq_full = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF/zheng07/0000/k.npy')
        #nkmodes = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
        dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_real_bias_z05.npz')
        k_arr = dataset['k_arr']
        
        #self.nkmodes = nkmodes_all[(kq_full<kmax)*(kq_full>kmin)]
        self.k = k_arr[(k_arr<kmax)*(k_arr>kmin)]
        self.grid = dataset['emulator_grids'][:, :, (k_arr<kmax)*(k_arr>kmin)]
    
    
    def valid_indices(self): 
        return np.arange(len(self.grid))[np.sum(np.isnan(self.grid), axis=(1,2)) == 0]
        
        
    def estimate_bias(self, isim, data_obs, nbar=None, sampler='emcee', verbose=True, **sampler_kwargs): 
        if sampler not in ['emcee', 'scipy']:
            print(f'{sampler} fitting not supported.')
            raise NotImplementedError 
            
        if not all(x in data_obs for x in ['p_obs', 'k_obs', 'nkmodes']): 
            raise ValueError('please provide data_obs including p_obs, k_obs, nkmodes')
            
        if verbose: print(f'Estimating biases for cosmo {isim}...')
        
        p_obs, k_obs, nkmodes = data_obs['p_obs'], data_obs['k_obs'], data_obs['nkmodes']
        
        p_term = self.grid[isim]
        p_obs = p_obs[(k_obs<self.kmax)*(k_obs>self.kmin)] 
        nkmodes = nkmodes[(k_obs<self.kmax)*(k_obs>self.kmin)]
        k_obs = k_obs[(k_obs<self.kmax)*(k_obs>self.kmin)]
        
        
        if sampler == 'emcee': 
        
            nwalkers, ndim = sampler_kwargs['nwalkers'], sampler_kwargs['ndim']
            nsteps, burn_in, thin = sampler_kwargs['nsteps'], sampler_kwargs['burn_in'], sampler_kwargs['thin']

            
            theta0 = bias_prior_sample(nwalkers, nbar=nbar)
            sampler_bias = emcee.EnsembleSampler(nwalkers, ndim, log_prob_bias, vectorize=True, 
                                                 args=(p_term, self.k, k_obs, nkmodes, p_obs, nbar))
            
            start = time.time()
            sampler_bias.run_mcmc(theta0, nsteps + burn_in, progress=True)
            if verbose: print("Time taken : ", time.time()-start)
            chains = sampler_bias.get_chain(flat=False, discard=burn_in, thin=thin)
            
            samples_bias = chains.reshape((-1, chains.shape[-1]))
            
            inferencedata = az.from_emcee(sampler_bias)
            
            if verbose: 
                print('emcee sampler summary: ')
                print(az.summary(inferencedata))

        elif self.sampler == 'scipy': 

            inits = bias_prior_sample(sampler_kwargs['nwalkers'], nbar=nbar)
            cov = sampler_kwargs.get('cov', 2*p_obs**2/nkmodes)
            llks, fits = [], []
            # do multiple fits with diff initializations 
            for binit in inits: 
                res = minimize(lp_jit, 
                                binit, 
                                args=(cov, k_obs, p_obs, self.k, p_term, None), #nbars[ihod]), 
                                jac=lp_grad, 
                                method=sampler_kwargs['method'])
                fits.append(res.x)
                llks.append(lp_jit(res.x, cov, k_obs, p_obs, self.k, p_term, None))

            # sort fits and llks by llks
            sorted_inds = np.argsort(llks)
            samples_bias = np.array(fits)[sorted_inds]

        return samples_bias
            
            
    def get_cov(self, isim, b_estimate=None, nbar=None, n_avg=500, data_obs=None, sampler=None, verbose=True, **sampler_kwargs): 
        if b_estimate is None: 
            if data_obs is None: 
                raise ValueError('please provide data_obs including p_obs, k_obs, nkmodes')
            if sampler is None or sampler_kwargs is None: 
                raise ValueError('please provide sampler args')
        else: 
            if data_obs is None: 
                raise ValueError('please provide data_obs including k_obs, nkmodes')
        
        k_obs, nkmodes = data_obs['k_obs'], data_obs['nkmodes']
        nkmodes = nkmodes[(k_obs<self.kmax)*(k_obs>self.kmin)]
        k_obs = k_obs[(k_obs<self.kmax)*(k_obs>self.kmin)]
        
        p_term = self.grid[isim]
        
        if b_estimate is None: 
            if verbose: print(f'Averaging over {n_avg} bias samples to estimate bias parameters...') 
            b_samples = self.estimate_bias(isim, data_obs, sampler=sampler, nbar=nbar, **sampler_kwargs)
            if n_avg > len(b_samples): n_avg = len(b_samples)
            b_estimate = np.mean(b_samples[np.random.choice(range(len(b_samples)), n_avg, replace=False)], axis=0)
            
        pk_theory = InterpolatedUnivariateSpline(self.k, compute_pk(b_estimate, self.k, p_term))
        
        return k_obs, 2*pk_theory(k_obs)**2/nkmodes
      
            
            
        
