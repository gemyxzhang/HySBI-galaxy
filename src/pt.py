import numpy as np
import sys, os, time 
import torch 
from torch import nn 
import arviz as az
from tqdm import trange

from scipy.optimize import minimize
from scipy.stats import norm, uniform

from utils import BoltzNet, HMC

import pocomc as pc
import emcee 
from scipy.interpolate import InterpolatedUnivariateSpline



def compute_pk(coeffs, k, t): 
    if np.shape(coeffs)[-1] != 7: 
        print(f'requires 7 bias parameters but only {np.shape(coeffs)[-1]} are given.')
        raise ValueError
        
    # if single coeff array with single p_term  
    if len(np.shape(coeffs)) == 1: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs 
    
        return b1**2.*t[0]+b1*b2*t[1]+b2**2.*t[2]+b1*bG2*t[3]+b1*bGamma3*t[4]+bG2**2.*t[5] \
            +b2*bG2*t[6]+cs*t[7]+Pshot+4.*a0*k**2.
    
    # if many sets of coeffs, each set with its own p_term (t) 
    elif len(np.shape(t)) > 2: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs.T
    
        return np.multiply(b1**2.,t[0].T).T+np.multiply(b1*b2, t[1].T).T+np.multiply(b2**2.,t[2].T).T \
            +np.multiply(b1*bG2,t[3].T).T+np.multiply(b1*bGamma3,t[4].T).T+np.multiply(bG2**2.,t[5].T).T \
            +np.multiply(b2*bG2,t[6].T).T+np.multiply(cs,t[7].T).T+Pshot[:, None] \
            +4.*np.multiply.outer(a0,k**2.)

    # if many sets of coeffs, sharing the same p_term (t) 
    else: 
        b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs.T
    
        return np.multiply.outer(b1**2.,t[0])+np.multiply.outer(b1*b2, t[1])+np.multiply.outer(b2**2.,t[2]) \
            +np.multiply.outer(b1*bG2,t[3])+np.multiply.outer(b1*bGamma3,t[4])+np.multiply.outer(bG2**2.,t[5]) \
            +np.multiply.outer(b2*bG2,t[6])+np.multiply.outer(cs,t[7])+Pshot[:, None] \
            +4.*np.multiply.outer(a0,k**2.)

'''
def bias_prior_sample(n, b1f=2):
    b1 = uniform(1, 3).rvs((n,1))
    b2 = norm(loc=0.412 - 2.143*b1f + 0.929*b1f**2 + 0.008*b1f**3 - 8./21.*(b1f - 1), scale=1.).rvs((n,1))
    bG2 = norm(loc=-2./7.*(b1f-1), scale=1.).rvs((n,1))
    #b2, bG2 = norm(loc=0, scale=1.).rvs((n,1)), norm(loc=0, scale=1.).rvs((n,1))
    bGamma3 = norm(loc=23.*(b1f-1.)/42., scale=1.).rvs((n,1))
    cs = norm(loc=0, scale=30).rvs((n,1))
    Pshot = norm(loc=0, scale=2).rvs((n,1))
    a0 = norm(loc=0, scale=2).rvs((n,1))
    
    return np.hstack((b1, b2, bG2, bGamma3, cs, Pshot, a0))
'''
def bias_prior_sample(n, b1_fid=None, nbar=None):
    if b1_fid is None: 
        b1 = uniform(1, 3).rvs((n,1))
    else: b1 = b1_fid[:n]
    b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
    bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
    #b2, bG2 = norm(loc=0, scale=1.).rvs((n,1)), norm(loc=0, scale=1.).rvs((n,1))
    bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))
    cs = norm(loc=0, scale=30).rvs((n,1))
    if nbar is None: Pshot = uniform(0, 20000).rvs((n,1))
    else: Pshot = norm(1/nbar, 0.2/nbar).rvs((n,1))
    a0 = norm(loc=0, scale=2*3000).rvs((n,1))
    
    return np.hstack((b1, b2, bG2, bGamma3, cs, Pshot, a0))

'''
def bias_prior(b, b1_fid=2): 
    lpr = 0
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = b 
    lpr += uniform(1, 4).logpdf(b1)
    lpr += norm(loc=0.412 - 2.143*b1_fid + 0.929*b1_fid**2 + 0.008*b1_fid**3 - 8./21.*(b1_fid - 1), scale=1.).logpdf(b2)
    lpr += norm(loc=-2./7.*(b1_fid-1), scale=1.).logpdf(bG2)
    #lpr += norm(loc=0, scale=1.).rvs() + norm(loc=0, scale=1.).rvs()
    lpr += norm(loc=23.*(b1_fid-1.)/42., scale=1.).logpdf(bGamma3)
    lpr += norm(loc=0, scale=30).logpdf(cs)
    lpr += norm(loc=0, scale=2).logpdf(Pshot)
    lpr += norm(loc=0, scale=2).logpdf(a0)
    
    return lpr
'''

def bias_prior(b, nbar=None): 
    lpr = 0
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = b 
    lpr += uniform(1, 3).logpdf(b1)
    lpr += norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).logpdf(b2)
    lpr += norm(loc=-2./7.*(b1-1), scale=1.).logpdf(bG2)
    #lpr += norm(loc=0, scale=1.).rvs() + norm(loc=0, scale=1.).rvs()
    lpr += norm(loc=23.*(b1-1.)/42., scale=1.).logpdf(bGamma3)
    lpr += norm(loc=0, scale=30).logpdf(cs)
    if nbar is None: lpr += uniform(0, 20000).logpdf(Pshot)
    else: lpr += norm(1/nbar, 0.2/nbar).logpdf(Pshot)
    lpr += norm(loc=0, scale=2*3000).logpdf(a0)
    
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


def log_like(theta, k, k_obs, p_obs, cov, models, device='cuda'): 
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32)).to(device)
    
    terms = [] 
    for m in models: 
        m_fn = m.interp(cosmop)
        terms.append(np.array([f(k_obs) for f in m_fn])) 

    p_pred = compute_pk(biasp, k_obs, terms)

    lp = -0.5*np.sum((p_pred - p_obs)**2/cov, axis=-1)
        
    return lp 


def log_prob(theta, k, k_obs, p_obs, cov, models, prior, nbar=None, device='cuda'):    
    lprior = log_prior(theta, prior, nbar=nbar)
    
    lp = log_like(theta, k, k_obs, p_obs, cov, models, device=device)

    return lp + lprior 


'''
def compute_pk_jax(coeffs, k, t): 
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = coeffs 
    
    return b1**2.*t[0]+b1*b2*t[1]+b2**2.*t[2]+b1*bG2*t[3]+b1*bGamma3*t[4]+bG2**2.*t[5] \
        +b2*bG2*t[6]+cs*t[7]+3000.*Pshot+12000.*a0*k**2.


def log_prob_bias_jax(biases): 
    biases = device_put(biases)
    
    lpr = bias_prior_jax(biases)
    p_pred = compute_pk_jax(biases, k_gpu, p_term_gpu)
    
    lp = -jnp.sum((jnp.interp(k_quijote_gpu, k_gpu, p_pred) - pq_obs_gpu)**2*nkmodes_gpu/pq_obs_gpu**2)/4
        
    lp += lpr 
    
    return lp


def bias_prior_jax(b, b1_fid=2): 
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, cs, Pshot, a0 = device_put(b) 
    
    lpr += jscipy.stats.uniform.logpdf(b1, 1, 3)
    lpr += jscipy.stats.norm.logpdf(b2, loc=0.412 - 2.143*b1_fid + 0.929*b1_fid**2 + 0.008*b1_fid**3 - 8./21.*(b1_fid - 1), scale=1.)
    lpr += jscipy.stats.norm.logpdf(bG2, loc=-2./7.*(b1_fid-1), scale=1.)
    #lpr += jscipy.stats.norm.logpdf(b2, 0, scale=1.) + jscipy.stats.norm.logpdf(bG2, 0, scale=1.)
    lpr += jscipy.stats.norm.logpdf(bGamma3, loc=23.*(b1_fid-1.)/42., scale=1.)
    lpr += jscipy.stats.norm.logpdf(cs, loc=0, scale=30)
    lpr += jscipy.stats.norm.logpdf(Pshot, loc=0, scale=2)
    lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=2)
    
    return lpr

lp_jit = jit(log_prob_bias_jax)
lp_grad = jit(grad(log_prob_bias_jax)) 
'''

class pt: 
    def __init__(self, kmin, kmax): 
        self.kmin, self.kmax = kmin, kmax 
        
        #kq_full = np.load('/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-N0001-FoF/zheng07/0000/k.npy')
        #nkmodes = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
        dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_real_bias.npz')
        k_arr = dataset['k_arr']
        
        #self.nkmodes = nkmodes_all[(kq_full<kmax)*(kq_full>kmin)]
        self.k = k_arr[(k_arr<kmax)*(k_arr>kmin)]
        self.grid = dataset['emulator_grids'][:, :, (k_arr<kmax)*(k_arr>kmin)]
    
    
    def valid_indices(self): 
        return np.arange(len(self.grid))[np.sum(np.isnan(self.grid), axis=(1,2)) == 0]
        
        
    def estimate_bias(self, isim, data_obs, nbar=None, sampler='emcee', verbose=True, **sampler_kwargs): 
        if sampler not in ['emcee']: #, 'pocomc']:
            print(f'{sampler} sampler not supported.')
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
        #elif self.sampler == 'pocomc': 
            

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
            b_estimate = np.mean(b_samples[np.random.choice(range(len(b_samples)), n_avg)], axis=0)
            
        pk_theory = InterpolatedUnivariateSpline(self.k, compute_pk(b_estimate, self.k, p_term))
        
        return k_obs, 2*pk_theory(k_obs)**2/nkmodes
      
            
            
        
