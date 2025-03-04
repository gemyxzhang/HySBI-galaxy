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


def compute_pk_rsd(coeffs, k_arr, t, fz): 
    '''
    Args:
    coeffs : np.array, shape (n, 11) or (11,), bias parameters
    k_arr : np.array, shape (n_k,), wavenumbers
    t : np.array, shape (n_terms,), theory terms
    fz : float, growth rate f(z)

    Returns:
    P0, P2, P4 : np.arrays, shape (n, n_k), power spectra at each k
    '''
    if np.shape(coeffs)[-1] != 11: 
        print(f'requires 11 bias parameters but only {np.shape(coeffs)[-1]} are given.')
        raise ValueError
        
    # if single coeff array with single p_term  
    if len(np.shape(coeffs)) == 1: 
        b1, b2, bG2, bGamma3, b4, cs0, cs2, cs4, Pshot, a0, a2 = coeffs 
    
        P0 = t[0]+b1*t[1]+b1**2.*t[2]+b2**2.*t[3]+b1*b2*t[4]+b2*t[5]+b1*bG2*t[6]+bG2*t[7] \
            +b2*bG2*t[8]+bG2**2.*t[9]+cs0*t[10]+bGamma3*b1*t[11]+bGamma3*t[12] \
            +pshot_norm*Pshot+a0*4.*pshot_norm*k_arr**2.+fz**2.*b4*k_arr**2.*(fz**2./9.+2.*fz*b1/7.+b1**2./5)*t[13] \
            +a2*(1./3.)*(4.*pshot_norm)*(k_arr/0.45)**2.
        P2 = t[14]+b1*t[15]+b1**2.*t[16]+b1*b2*t[17]+b2*t[18]+b1*bG2*t[19]+bG2*t[20]+b2**2.*t[21]+b2*bG2*t[22] \
            +bG2**2.*t[23]+cs2*t[24]+bGamma3*t[25]+fz**2.*b4*k_arr**2.*(fz**2.*70.+165.*fz*b1+99.*b1**2.)*4./693.*t[13] \
            +a2*(4.*pshot_norm)*(2./3.)*(k_arr/0.45)**2.
        P4 = t[26]+b1*t[27]+b1**2.*t[28]+b2*t[29]+bG2*t[30]+b1*b2*t[31]+b1*bG2*t[32]+b2**2.*t[33]+b2*bG2*t[34]+bG2**2*t[35] \
            +cs4*t[13]*16./35.+fz**2.*b4*k_arr**2.*(fz**2.*210./143.+30.*fz*b1/11.+b1**2.)*8./35.*t[13]
    
    # if many sets of coeffs, each set with its own p_term (t) or 
    # if many sets of coeffs, sharing the same p_term (t) 
    else:  
        b1, b2, bG2, bGamma3, b4, cs0, cs2, cs4, Pshot, a0, a2 = coeffs.T 

        P0 = t[0]+b1[:,None]*t[1]+b1[:,None]**2.*t[2]+b2[:,None]**2.*t[3]+(b1*b2)[:,None]*t[4]+b2[:,None]*t[5] \
            +(b1*bG2)[:,None]*t[6]+bG2[:,None]*t[7]+(b2*bG2)[:,None]*t[8]+bG2[:,None]**2.*t[9]+cs0[:,None]*t[10] \
            +(bGamma3*b1)[:,None]*t[11]+bGamma3[:,None]*t[12]+pshot_norm*Pshot[:,None]+4.*pshot_norm*a0[:,None]*k_arr**2. \
            +fz**2.*b4[:,None]*k_arr**2.*(fz**2./9.+2.*fz*b1[:,None]/7.+b1[:,None]**2./5)*t[13] \
            +(1./3.)*(4.*pshot_norm)*a2[:,None]*(k_arr/0.45)**2.
        P2 = t[14]+b1[:,None]*t[15]+b1[:,None]**2.*t[16]+(b1*b2)[:,None]*t[17]+b2[:,None]*t[18]+(b1*bG2)[:,None]*t[19] \
            +bG2[:,None]*t[20]+b2[:,None]**2.*t[21]+(b2*bG2)[:,None]*t[22]+bG2[:,None]**2.*t[23]+cs2[:,None]*t[24] \
            +bGamma3[:,None]*t[25]+fz**2.*b4[:,None]*k_arr**2.*(fz**2.*70.+165.*fz*b1[:,None]+99.*b1[:,None]**2.)*4./693.*t[13] \
            +(2./3.)*(4.*pshot_norm)*a2[:,None]*(k_arr/0.45)**2.
        P4 = t[26]+b1[:,None]*t[27]+b1[:,None]**2.*t[28]+b2[:,None]*t[29]+bG2[:,None]*t[30]+(b1*b2)[:,None]*t[31] \
            +(b1*bG2)[:,None]*t[32]+b2[:,None]**2.*t[33]+(b2*bG2)[:,None]*t[34]+bG2[:,None]**2.*t[35] \
            +cs4[:,None]*t[13]*16./35.+fz**2.*b4[:,None]*k_arr**2.*(fz**2.*210./143.+30.*fz*b1[:,None]/11.+b1[:,None]**2.)*8./35.*t[13]

    return P0, P2, P4


def bias_prior_sample(n, b1_fid=None, nbar=None, partial=False, seed=0):
    '''
    Args:
    n : int, number of samples to draw
    b1_fid : float, fiducial value of b1; if None, draw from uniform(0, 4)
    nbar : float, number density of galaxies in Mpc^-3; if None, draw from uniform(0, 20000)
    partial : bool, if True, do not draw the bias parameters b1, b2, bG2, bGamma3 

    Returns:
    biases : np.array, shape (n, 7), samples of bias parameters
    '''
    rng = np.random.default_rng(seed)
    if not partial:
        if b1_fid is None: 
            b1 = uniform(0, 4).rvs((n,1), random_state=rng)
        else: b1 = b1_fid[:n]
        # b2 = norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).rvs((n,1))
        # bG2 = norm(loc=-2./7.*(b1-1), scale=1.).rvs((n,1))
        b2, bG2 = norm(loc=0, scale=1.).rvs((n,1), random_state=rng), norm(loc=0, scale=1.).rvs((n,1), random_state=rng)
        #bGamma3 = norm(loc=23.*(b1-1.)/42., scale=1.).rvs((n,1))
        # bG2 = norm(loc=-2, scale=2).rvs((n,1))
        bGamma3 = norm(loc=-1, scale=4).rvs((n,1), random_state=rng)

        # very broad priors 
        #b2, bG2, bGamma3 = norm(loc=0, scale=4).rvs((n,1)), norm(loc=0, scale=4).rvs((n,1)), norm(loc=0, scale=16).rvs((n,1))

    if nbar is None: 
        Pshot = uniform(0, 3).rvs((n,1), random_state=rng)
        a0 = norm(loc=0, scale=1).rvs((n,1), random_state=rng)
        a2 = norm(loc=0, scale=1).rvs((n,1), random_state=rng)
    else: 
        # Pshot = norm(1/nbar/pshot_norm, 0.2/nbar/pshot_norm).rvs((n,1), random_state=rng)
        # a0 = norm(loc=0, scale=1/nbar/pshot_norm).rvs((n,1), random_state=rng)
        # a2 = norm(loc=0, scale=1/nbar/pshot_norm).rvs((n,1), random_state=rng)

        Pshot = norm(1/nbar/pshot_norm, 1/nbar/pshot_norm).rvs((n,1), random_state=rng)
        a0 = norm(loc=0, scale=2.5/nbar/pshot_norm).rvs((n,1), random_state=rng)
        a2 = norm(loc=0, scale=2/nbar/pshot_norm).rvs((n,1), random_state=rng)

    # c0 = norm(loc=0, scale=30).rvs((n,1), random_state=rng)
    # c2 = norm(loc=30, scale=30).rvs((n,1), random_state=rng)
    # c4 = norm(loc=0, scale=30).rvs((n,1), random_state=rng)
    # b4 = norm(loc=500, scale=500).rvs((n,1), random_state=rng)

    c0 = norm(loc=0, scale=150).rvs((n,1), random_state=rng)
    c2 = norm(loc=30, scale=150).rvs((n,1), random_state=rng)
    c4 = norm(loc=0, scale=60).rvs((n,1), random_state=rng)
    b4 = norm(loc=500, scale=500).rvs((n,1), random_state=rng)

    if partial: 
        return np.hstack((b4, c0, c2, c4, Pshot, a0, a2))
    else:
        return np.hstack((b1, b2, bG2, bGamma3, b4, c0, c2, c4, Pshot, a0, a2))


def bias_prior(b, nbar=None, partial=False): 
    lpr = 0
    b1, b2, bG2, bGamma3, b4, c0, c2, c4, Pshot, a0, a2 = b
    
    if not partial:
        lpr += uniform(0, 4).logpdf(b1)
        lpr += norm(loc=0, scale=3.).logpdf(b2)
        lpr += norm(loc=0, scale=3.).logpdf(bG2)
        # lpr += uniform(1, 5).logpdf(b1)
        # lpr += norm(loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.).logpdf(b2)
        # lpr += norm(loc=-2./7.*(b1-1), scale=1.).logpdf(bG2)
        #lpr += norm(loc=23.*(b1-1.)/42., scale=1.).logpdf(bGamma3)
        #lpr += norm(loc=-2, scale=2).logpdf(bG2)
        lpr += norm(loc=-1, scale=4).logpdf(bGamma3)
        
        ## broad priors 
        '''
        lpr += norm(loc=0, scale=4).logpdf(b2)
        lpr += norm(loc=0, scale=4).logpdf(bG2)
        lpr += norm(loc=0, scale=16).logpdf(bGamma3)
        '''

    # lpr += norm(loc=0, scale=30).logpdf(c0)
    # lpr += norm(loc=30, scale=30).logpdf(c2)
    # lpr += norm(loc=0, scale=30).logpdf(c4)
    # lpr += norm(loc=500, scale=500).logpdf(b4)

    lpr += norm(loc=0, scale=150).logpdf(c0)
    lpr += norm(loc=30, scale=150).logpdf(c2)
    lpr += norm(loc=0, scale=60).logpdf(c4)
    lpr += norm(loc=500, scale=500).logpdf(b4)

    if nbar is None: 
        lpr += uniform(0, 5).logpdf(Pshot)
        lpr += norm(loc=0, scale=1).logpdf(a0)
        lpr += norm(loc=0, scale=1).logpdf(a2)
    else: 
        # lpr += norm(1/nbar/pshot_norm, 0.2/nbar/pshot_norm).logpdf(Pshot)
        # lpr += norm(loc=0, scale=1/nbar/pshot_norm).logpdf(a0)
        # lpr += norm(loc=0, scale=1/nbar/pshot_norm).logpdf(a2)
        lpr += norm(1/nbar/pshot_norm, 1/nbar/pshot_norm).logpdf(Pshot)
        lpr += norm(loc=0, scale=2.5/nbar/pshot_norm).logpdf(a0)
        lpr += norm(loc=0, scale=2/nbar/pshot_norm).logpdf(a2)
    
    return lpr

def cov_rsd(p, nkmodes): 
    if len(p) == 3: p0, p2, p4 = p
    elif len(p) == 2: p0, p2 = p; p4 = 0
    else: p0 = p[0]; p2 = 0; p4 = 0

    nkbins = len(p0)

    cov00 = np.eye(nkbins)*(2*(p0**2 + 1/5*p2**2 + 1/9*p4**2)/nkmodes)[..., None, :]
    if type(p2) is not int:
        cov02 = np.eye(nkbins)*(2*(2*p0*p2 + 2/7*p2**2 + 4/7*p2*p4 + 100/693*p4**2)/nkmodes)[..., None, :]
        cov22 = np.eye(nkbins)*(2*(5*p0**2 + 20/7*p0*p2 + 20/7*p0*p4 + 15/7*p2**2 + 120/77*p2*p4 + 8945/9009*p4**2)/nkmodes)[..., None, :]
        if type(p4) is not int: 
            cov04 = np.eye(nkbins)*(2*(18/35*p2**2 + 2*p0*p4 + 40/77*p2*p4 + 162/1001*p4**2)/nkmodes)[..., None, :]
            cov24 = np.eye(nkbins)*(2*(36/7*p0*p2 + 200/77*p0*p4 + 108/77*p2**2 + 3578/1001*p2*p4 + 900/1001*p4**2)/nkmodes)[..., None, :]
            cov44 = np.eye(nkbins)*(2*(9*p0**2 + 360/77*p0*p2 + 2916/1001*p0*p4 + 16101/5005*p2**2 + 3240/1001*p2*p4 + 42849/17017*p4**2)/nkmodes)[..., None, :]

            cov = np.block([[cov00, cov02, cov04], [cov02.T, cov22, cov24], [cov04.T, cov24.T, cov44]])
        else: 
            cov = np.block([[cov00, cov02], [cov02.T, cov22]])
    else: 
        cov = cov00
    
    return cov


def bias_like_rsd(biases, p_terms, k, k_obs, p_obs, cov_inv, fz): 
    if len(p_obs) != len(cov_inv): 
        p_obs = jnp.concatenate(p_obs, axis=-1)

    ps_theory = compute_pk_rsd(biases, k, p_terms, fz)

    p_preds = []
    for i in range(len(ps_theory[0])): 
        p_temp = []
        for j in range(int(len(cov_inv)//len(k_obs))): 
            p_temp.append(InterpolatedUnivariateSpline(k, ps_theory[j][i])(k_obs))
        p_preds.append(np.concatenate(p_temp, axis=-1))
    
    p_preds = np.array(p_preds)

    pdiff = p_obs - p_preds
    #lp = -0.5*np.linalg.slogdet(cov)[1] - 1/2*np.diag(pdiff @ cov_inv @ pdiff.T)
    lp = -1/2*np.diag(pdiff @ cov_inv @ pdiff.T)
    
    return lp


def log_prob_bias_rsd(biases, p_terms, k, k_obs, p_obs, cov_inv, fz, nbar=None, biases_field=None):
    if biases_field is not None: 
        biases = np.concatenate((np.tile(biases_field, (len(biases), 1)), biases), axis=-1)
    lpr = bias_prior(biases.T, nbar=nbar, partial=biases_field is not None)
    lp = bias_like_rsd(biases, p_terms, k, k_obs, p_obs, cov_inv, fz)
        
    return lp + lpr


def log_prior(theta, prior, nbar=None): 
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32))
    
    lprior = prior.log_prob(cosmop).detach().numpy()
    
    lprior += bias_prior(biasp.T, nbar=nbar)
    
    return lprior


def log_like(theta, k_obs, p_obs, cov_inv, fz, models, device='cuda'): 
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32)).to(device)
    
    terms = [] 
    for m in models: 
        m_fn = m.interp(cosmop)
        terms.append(np.array([f(k_obs) for f in m_fn])) 

    p_pred = compute_pk_rsd(biasp, k_obs, terms, fz)
    p_pred = np.concatenate([*p_pred], axis=-1)[:, :len(p_obs)]

    pdiff = p_obs - p_pred
    lp = -1/2*np.diag(pdiff @ cov_inv @ pdiff.T)
    return lp 


def log_prob(theta, k_obs, p_obs, cov_inv, fz_model, models, prior, nbar=None, device='cuda'):    
    fz = fz_model.predict(torch.from_numpy(theta[:, :5].astype(np.float32)).to(device))
    lprior = log_prior(theta, prior, nbar=nbar)
    
    lp = log_like(theta, k_obs, p_obs, cov_inv, fz, models, device=device)

    return lp + lprior 


# jaxified functions 

def bias_prior_rsd_jax(b, nbar, partial): 
    lpr = 0
    lpr = device_put(lpr)
    
    b1, b2, bG2, bGamma3, b4, cs0, cs2, cs4, Pshot, a0, a2 = device_put(b) 
    
    if not partial: 
        lpr += jscipy.stats.uniform.logpdf(b1, 1, 3)
        lpr += jscipy.stats.norm.logpdf(b2, loc=0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3 - 8./21.*(b1 - 1), scale=1.)
        lpr += jscipy.stats.norm.logpdf(bG2, loc=-2./7.*(b1-1), scale=1.)
        lpr += jscipy.stats.norm.logpdf(bGamma3, loc=23.*(b1-1.)/42., scale=1.)

    lpr += jscipy.stats.norm.logpdf(cs0, loc=0, scale=30)
    lpr += jscipy.stats.norm.logpdf(cs2, loc=30, scale=30)
    lpr += jscipy.stats.norm.logpdf(cs4, loc=0, scale=30)
    lpr += jscipy.stats.norm.logpdf(b4, loc=500, scale=500)

    if nbar is None: 
        lpr += jscipy.stats.uniform.logpdf(Pshot, loc=0, scale=5)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1)
        lpr += jscipy.stats.norm.logpdf(a2, loc=0, scale=1)
    else: 
        lpr += jscipy.stats.norm.logpdf(Pshot, loc=1/nbar/pshot_norm, scale=0.2/nbar/pshot_norm)
        lpr += jscipy.stats.norm.logpdf(a0, loc=0, scale=1/nbar/pshot_norm)
        lpr += jscipy.stats.norm.logpdf(a2, loc=0, scale=1/nbar/pshot_norm)
    
    return lpr


def log_prob_like_minimize_rsd_jax(biases, cov_inv, k_obs, p_obs, k_theory, p_term, nbar, fz, biases_field): 
    if len(p_obs) == 3: 
        p_obs = jnp.concatenate(p_obs, axis=-1)

    if biases_field is not None: 
        biases = jnp.concatenate((biases_field, biases), axis=-1)

    p0, p2, p4 = compute_pk_rsd(biases, k_theory, p_term, fz)
    p0 = jnp.interp(k_obs, k_theory, p0)
    p2 = jnp.interp(k_obs, k_theory, p2)
    p4 = jnp.interp(k_obs, k_theory, p4)
    
    pdiff = p_obs - jnp.concatenate((p0, p2, p4), axis=-1)
    lp = 0.5*pdiff @ cov_inv @ pdiff.T - bias_prior_rsd_jax(biases, nbar=nbar, partial=biases_field is not None)
    return lp

lp_jit = jit(log_prob_like_minimize_rsd_jax)
lp_grad = jit(grad(log_prob_like_minimize_rsd_jax)) 


class pt: 
    def __init__(self, kmin, kmax): 
        self.kmin, self.kmax = kmin, kmax 
        
        dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_rsd_bias_z05.npz')
        k_arr = dataset['k_arr']

        self.fzs = dataset['fzs']
        
        #self.nkmodes = nkmodes_all[(kq_full<kmax)*(kq_full>kmin)]
        self.k = k_arr[(k_arr<kmax)*(k_arr>kmin)]
        self.grid = dataset['emulator_grids'][:, :, (k_arr<kmax)*(k_arr>kmin)]
    
    
    def valid_indices(self): 
        return np.arange(len(self.grid))[np.sum(np.isnan(self.grid), axis=(1,2)) == 0]
        
        
    def estimate_bias(self, isim, data_obs, nbar=None, sampler='emcee', verbose=True, biases_field=None, **sampler_kwargs): 
        if sampler not in ['emcee', 'scipy']:
            print(f'{sampler} fitting not supported.')
            raise NotImplementedError 
            
        if not all(x in data_obs for x in ['p_obs', 'k_obs', 'nkmodes', 'fz']): 
            raise ValueError('please provide data_obs including p_obs, k_obs, nkmodes, fz')
            
        if verbose: print(f'Estimating biases for cosmo {isim}...')
        
        p_obs, k_obs, nkmodes, fz = data_obs['p_obs'], data_obs['k_obs'], data_obs['nkmodes'], data_obs['fz']
        
        fz = self.fzs[isim]
        p_term = self.grid[isim]
        p_obs = [p[(k_obs<self.kmax)*(k_obs>self.kmin)] for p in p_obs]
        nkmodes = nkmodes[(k_obs<self.kmax)*(k_obs>self.kmin)]
        k_obs = k_obs[(k_obs<self.kmax)*(k_obs>self.kmin)]

        cov = sampler_kwargs.get('cov', cov_rsd(p_obs, nkmodes))
        cov_inv = np.linalg.inv(cov)
        
        if sampler == 'emcee': 
        
            nwalkers, ndim = sampler_kwargs['nwalkers'], sampler_kwargs['ndim']
            nsteps, burn_in, thin = sampler_kwargs['nsteps'], sampler_kwargs['burn_in'], sampler_kwargs['thin']

            
            theta0 = bias_prior_sample(nwalkers, nbar=nbar, partial=biases_field is not None)
            sampler_bias = emcee.EnsembleSampler(nwalkers, ndim, log_prob_bias_rsd, vectorize=True, 
                                                 args=(p_term, self.k, k_obs, p_obs, cov_inv, fz, nbar, biases_field))
            
            start = time.time()
            sampler_bias.run_mcmc(theta0, nsteps + burn_in, progress=True)
            if verbose: print("Time taken : ", time.time()-start)
            chains = sampler_bias.get_chain(flat=False, discard=burn_in, thin=thin)
            
            samples_bias = chains.reshape((-1, chains.shape[-1]))
            
            inferencedata = az.from_emcee(sampler_bias)
            
            if verbose: 
                print('emcee sampler summary: ')
                print(az.summary(inferencedata))

        elif sampler == 'scipy': 

            inits = bias_prior_sample(sampler_kwargs['nwalkers'], nbar=nbar, partial=biases_field is not None)
            llks, fits = [], []
            # do multiple fits with diff initializations 
            for binit in inits: 
                res = minimize(lp_jit, 
                                binit,
                                args=(cov_inv, k_obs, p_obs, self.k, p_term, nbar, fz, biases_field),
                                jac=lp_grad, 
                                method=sampler_kwargs['method'])
                fits.append(res.x)
                llks.append(lp_jit(res.x, cov, k_obs, p_obs, self.k, p_term, nbar, fz, biases_field))

            # sort fits and llks by llks
            sorted_inds = np.argsort(llks)
            samples_bias = np.array(fits)[sorted_inds]

        if biases_field is not None: 
            samples_bias = np.concatenate((np.ones((len(samples_bias), 1))*biases_field, samples_bias), axis=-1)

        return samples_bias
            
            
    def get_cov(self, isim, b_estimate=None, nbar=None, n_avg=500, data_obs=None, sampler=None, verbose=True, **sampler_kwargs): 
        if b_estimate is None: 
            if data_obs is None: 
                raise ValueError('please provide data_obs including p_obs, k_obs, nkmodes, fz')
            if sampler is None or sampler_kwargs is None: 
                raise ValueError('please provide sampler args')
        else: 
            if data_obs is None: 
                raise ValueError('please provide data_obs including k_obs, nkmodes, fz')
        
        k_obs, nkmodes, fz = data_obs['k_obs'], data_obs['nkmodes'], data_obs['fz']
        nkmodes = nkmodes[(k_obs<self.kmax)*(k_obs>self.kmin)]
        k_obs = k_obs[(k_obs<self.kmax)*(k_obs>self.kmin)]
        
        p_term = self.grid[isim]
        
        if b_estimate is None: 
            if verbose: print(f'Averaging over {n_avg} bias samples to estimate bias parameters...') 
            b_samples = self.estimate_bias(isim, data_obs, sampler=sampler, nbar=nbar, **sampler_kwargs)
            if n_avg > len(b_samples): n_avg = len(b_samples)
            b_estimate = np.mean(b_samples[np.random.choice(range(len(b_samples)), n_avg, replace=False)], axis=0)
            
        p_ell = compute_pk_rsd(b_estimate, self.k, p_term, fz)
        pk_theory = [InterpolatedUnivariateSpline(self.k, p)(k_obs) for p in p_ell]
        
        return k_obs, cov_rsd(pk_theory, nkmodes)
      
            
            
        
