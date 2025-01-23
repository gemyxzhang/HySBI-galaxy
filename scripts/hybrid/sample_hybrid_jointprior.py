import numpy as np
import os, sys, time

sys.path.append('../../src/sbi/')
import sbitools
import loader_hybrid, loader_pk
from sbi.utils.posterior_ensemble import NeuralPosteriorEnsemble

sys.path.append('../../src/')
from utils import BoltzNet, set_seed
import pt, pt_rsd
from bias_hod import folder_path
from bias_hod import loader as loader_bias

from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.stats import norm, uniform
import argparse
import emcee
import pocomc as pc
import torch

# for diagnostics 
import arviz as az 

set_seed(42)

parser = argparse.ArgumentParser(description='Arguments for simulations to run')
parser.add_argument('--isim', type=int, help='Simulation number to run')
parser.add_argument('--ihod', type=int, default=0, help='hod number for simulation to run')
parser.add_argument('--field', action='store_true', help='use field bias fits')
parser.add_argument('--npos', type=int, default=10, help='number of posterior')
parser.add_argument('--sampler', default='emcee') 
parser.add_argument('--testsims', default=False, action='store_true')
parser.add_argument('--no-testsims', dest='testsims', action='store_false')
parser.add_argument('--cfgfolder', type=str, help='folder of the sweep')
parser.add_argument('--biasprior_folder', type=str, help='folder of the bias prior sweep', default='/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/bias_nocounter_hodpcp/fieldpk_real/FoF-zheng07-ngal2.5E+05to1.0E+06-snpe/')
parser.add_argument('--subdata', default=False, action='store_true', help='whether to load data from subvols')
parser.add_argument('--no-subdata', dest='subdata', action='store_false')
parser.add_argument('--varycov', default=False, action='store_true')
parser.add_argument('--no-varycov', dest='varycov', action='store_false')
parser.add_argument('--dk', type=int, default=1)
args = parser.parse_args()


device = 'cuda' if torch.cuda.is_available() else 'cpu'
nposterior = args.npos
ihod = args.ihod 


nocounter = True if 'nocounter' in args.biasprior_folder else False
hod_cond = True if 'hodp' in args.biasprior_folder else False
cosmo_cond = True if 'cp' in args.biasprior_folder else False

# Setup paths for saving 
base_path = "/n/home02/gemzhang/repos/HySBI-galaxy/networks/hybrid/"
cfg_path = f"{base_path}/{args.cfgfolder}/"
if not os.path.isdir(cfg_path):
    print(f'Configuration folder does not exist at path {cfg_path}.\nCheck cfgfolder argument')
    sys.exit()

    
# get sweepdict and data
print("\nloading sweep")
sweepdict = sbitools.setup_sweepdict(cfg_path)
cfg = sweepdict['cfg']

try: cfg.ell
except: cfg.ell = 4 

if args.subdata:
    save_path = cfg_path.replace('networks/hybrid/', f'samples/jointprior{cfg.splits}_sub/') 
else:
    if args.dk == 1: save_path = cfg_path.replace('networks/hybrid/', f'samples/jointprior{cfg.splits}/') 
    else:
        save_path = cfg_path.replace('networks/hybrid/', f'samples/jointprior{cfg.splits}_dk{args.dk:n}/') 
save_path += f'{cfg.hod_model}/'

flow_cond = 'cp' if cosmo_cond else ''
flow_cond += 'hodp' if hod_cond else '' 
save_path += f'fieldbias/ens{nposterior}/{args.sampler}/flowprior_{flow_cond}/' if args.field else f'pkbias/ens{nposterior}/{args.sampler}/flowprior_{flow_cond}/'
if args.varycov:
    save_path = save_path[:-1] + '_varycov/'

nbias = 7 if cfg.pktype == 'real' else 11 
masks_ngal = np.load(cfg.path + f'mask_ngal{cfg.ngalmin:.1E}to{cfg.ngalmax:.1E}.npy')

# load PT object
pt_obj = pt.pt(cfg.kmin, 0.2) if cfg.pktype == 'real' else pt_rsd.pt(cfg.kmin, 0.2)

## set isim 
if args.testsims:
    testidx = np.load(f'/n/home02/gemzhang/repos/HySBI-galaxy/analysis/test-N2000-f{1-cfg.train_fraction}-S{cfg.seed}.npy')
    pt_inds = pt_obj.valid_indices()  # indices where PT terms from CLASS are not nan 
    testidx = list(set(testidx).intersection(set(pt_inds)))
    isim = testidx[args.isim]
else:
    isim = args.isim

if not masks_ngal[isim, ihod]: sys.exit(f"Simulation {isim} hod {ihod} not in ngal range.")
else: idxsim = sum(masks_ngal.flat[:isim*len(masks_ngal[0])+ihod])

# get sweepdict for informative bias prior 
path_biasprior = base_path.replace('hybrid/', 'bias_prior/')
print(f"\nloading bias prior sweep from {path_biasprior}")
cfg.field = args.field 
cfg.hod_cond = True 
#path_biasprior = folder_path(cfg, path_biasprior)
path_biasprior = args.biasprior_folder # '/n/home02/gemzhang/repos/HySBI-galaxy/networks/bias_prior/bias_nocounter_hodpcp/fieldpk_real/FoF-zheng07-ngal2.5E+05to1.0E+06-snpe/'
sweepdict_bias = sbitools.setup_sweepdict(path_biasprior)
log_pshot = sweepdict_bias['cfg_dict'].get('log_pshot', True) 
if log_pshot: print('logging pshot in the bias flow prior')
scaler_bias_hodp = sbitools.load_scaler(path_biasprior, fname='scaler_hodp.pkl')
print('scaler min, scale for bias prior hod params : ', scaler_bias_hodp.min_, scaler_bias_hodp.scale_)

path_biasdata = sweepdict_bias['cfg_dict']['data_path']
bias_filename = f'biases_pk_{cfg.pktype}_partial' if args.field else f'biases_pk_{cfg.pktype}_full'
bias_suffix = '' if cfg.ell == 4 else f'_ell{cfg.ell}'
_, _, biases_sim = loader_bias(f'{path_biasdata}', idx0=0, idx1=2000, simtype='LHC', 
                               ngal_bounds=[2.5e5, 1e6], filename=bias_filename, 
                               field_bias=args.field, suffix=bias_suffix, reload=False, save=False)

# path for emulators 
path_models = base_path.replace('hybrid/', f'emulators/{cfg.pktype}/bs40_nhid1000/k001to255/')
k_emulator = np.load(path_models + 'k_emulators.npy')


# load NN models
n_models = 8 if cfg.pktype == 'real' else 36 
models = [] 
# load trained emulators for each of the 8 PT terms 
for i in range(n_models): 
    m = BoltzNet(None, d_in=5, d_out=len(k_emulator), nhidden=1000, log_it=False).to(device) 
    m.load_model(path_models + f'term{i}')
    models.append(m) 

if cfg.pktype == 'rsd': 
    fz_model = BoltzNet(None, d_in=5, d_out=1, nhidden=1000, log_it=False).to(device) 
    fz_model.load_model(path_models + 'fz')
else: 
    fz_model = None 
    
# set up save dir 
print(f"Sample for LH {isim} hod {ihod}, realization {idxsim} in ngal range {cfg.ngalmin:.1E} to {cfg.ngalmax:.1E}")
os.makedirs(save_path, exist_ok=True)
print("samples will be saved at : ", save_path)
'''
if os.path.isfile(f"{save_path}LH{isim}hod{ihod}.npy"):
    print(f"Already sampled. File {save_path}LH{isim}hod{ihod}.npy already exists. Exiting.")
    sys.exit()
'''

################################################
# load and process data

# setup full-sim large scale data for estimating cov of PT likelihood (not standardized) 
print("\nSetting up large scale data")
nbar = np.load(f'{cfg.path}/{isim:04d}/gals.npy')[ihod, 0]/1e9 
if cfg.pktype == 'real': 
    pk = np.load(cfg.path + f'/{isim:04d}/power.npy')[ihod]
else: 
    pk = np.load(cfg.path + f'/{isim:04d}/power_ell.npy')[ihod]
k =  np.load(cfg.path + '/0000/k.npy')
nkmodes = np.load('/n/home02/gemzhang/repos/HySBI-galaxy/analysis/nmodes_quijote.npy')
idx = (k > cfg.kmin) & (k < cfg.ksplit)
klarge, pk_large_data, nkmodes_large = k[idx], pk[idx].T, nkmodes[idx]
#loader_pk.lh_features(dotdict({'kmin':  cfg.kmin, 'kmax': cfg.ksplit, 'offset_amp': None}))

print("shape of large scale data after kcut: ", pk_large_data.shape)
cov = np.diag(2*pk_large_data**2/nkmodes_large) if cfg.pktype == 'real' else pt_rsd.cov_rsd(pk_large_data[0], pk_large_data[1], pk_large_data[2], nkmodes_large)
cov_inv = np.linalg.inv(cov)
if cfg.pktype == 'rsd': pk_large_data = pk_large_data.flatten()

'''
ptcov_path = f'/n/home02/gemzhang/repos/HySBI-galaxy/analysis/ptcov/kmax{cfg.ksplit}/isim{isim}.npy'
os.makedirs(os.path.dirname(ptcov_path), exist_ok=True)
if os.path.exists(ptcov_path):
    cov = np.load(ptcov_path)
    print("Cov matrix loaded from : ", ptcov_path, flush=True)
else: 
    # get estimated cov matrix for large scale likelihood 
    k_cov, cov = pt_obj.get_cov(isim, data_obs={'p_obs': pk, 'k_obs': k, 'nkmodes': nkmodes}, sampler='emcee', 
                                nwalkers=15, ndim=7, nsteps=20000, thin=5, burn_in=1000)
    cov = cov[(k_cov > cfg.kmin) & (k_cov < cfg.ksplit)]
    np.save(ptcov_path, cov)
'''

# setup large-scale conditioning for small scale sbi
kcond, pk_cond, _ = loader_hybrid.pkcond(cfg, masks_ngal=masks_ngal)
pk_cond = pk_cond[idxsim]

# setup small scale pk 
print("\nSetting up small scale data")
if args.subdata: 
    ksmall, pk_small_data, _ = loader_hybrid.lh_features(cfg, masks_ngal=masks_ngal)
    pk_small_data = pk_small_data[idxsim]
else:
    #ksmall, pk_small, _ = loader_pk.lh_features(cfg, dk=args.dk)
    ktemp, pk_small, _ = loader_pk.lh_features(cfg, dk=args.dk, masks_ngal=masks_ngal)
    pk_small = pk_small[idxsim]
    
    # interpolate the full-sim data so that we have pk matching k bins from subvol data (subvol data are used during training) 
    ksmall, _, _ = loader_hybrid.lh_features(cfg, masks_ngal=masks_ngal)
    idx = (ksmall > cfg.ksplit) & (ksmall < cfg.kmax)
    ksmall = ksmall[idx]

    if cfg.pktype == 'rsd': 
        pk_small = pk_small.reshape(-1, len(ktemp))
        pk_small_data = [] 
        for pk_temp in pk_small: 
            pk_small_data += list(InterpolatedUnivariateSpline(ktemp, pk_temp)(ksmall)) 
        pk_small_data = np.array(pk_small_data)
    else: 
        pk_fn = InterpolatedUnivariateSpline(ktemp, pk_small)
        pk_small_data = pk_fn(ksmall)

if sweepdict['scaler'] is not None:
    pk_small_data = sbitools.standardize(pk_small_data.reshape(1, -1).copy(), scaler=sweepdict['scaler'], log_transform=cfg.logit)[0]
    pk_small_data = pk_small_data[0] #remove batch dimension

    
# determine cosmo+hod params prior 
_,hod_params = loader_hybrid.hod_params(cfg, masks_ngal=masks_ngal)  # standardized hod params 
lh_params = sbitools.quijote_params()[0]
lh_params = np.repeat(lh_params, masks_ngal.sum(axis=1), axis=0)
lhhod_params = np.hstack((lh_params, hod_params.reshape(-1, hod_params.shape[-1])))
prior = sbitools.sbi_prior(lhhod_params, offset=0., round=False)

# prior_bias = sbitools.sbi_prior(sbitools.standardize(biases_sim, scaler=sweepdict_bias['scaler'], log_transform=False)[0],
#                                 offset=0., round=False)

################################################

# get sbi log probs 
sweepid = sweepdict['sweepid']    
posteriors = []
for j in range(nposterior):
    name = sweepdict['names'][j]
    model_path = f"{cfg.analysis_path}/{sweepid}/{name}/"
    posteriors.append(sbitools.load_posterior(model_path))

posteriors_bias = [] 
for j in range(nposterior):
    name = sweepdict_bias['names'][j]
    model_path = f"{path_biasprior}/{sweepdict_bias['sweepid']}/{name}/"
    posteriors_bias.append(sbitools.load_posterior(model_path))

ensemble_bias = NeuralPosteriorEnsemble(posteriors=posteriors_bias)

def log_prob_small(theta, data):
    batch = theta.shape[0]
    theta = torch.from_numpy(theta.astype(np.float32))
    data = torch.from_numpy(np.array([data]*batch).astype(np.float32).reshape(batch, data.shape[-1]))
    weights = 1/nposterior
    logweights = np.log(weights)
    lks = np.stack([logweights + p.potential_fn.likelihood_estimator.log_prob(data, theta).detach() for p in posteriors], axis=0)
    lk = torch.logsumexp(torch.from_numpy(lks), dim=0).detach().numpy()  # add over posteriors 
    return lk


def log_prob_large_vec(theta, k_obs, p_obs, cov_inv):
    '''
    large scale PT likelihood: log_prob=-1/2*sum_k (p_theory(k)-p_obs(k))^2/var(p(k))
    '''
    cosmop, biasp = theta[:, :5], theta[:, 5:]
    cosmop = torch.from_numpy(cosmop.astype(np.float32)).to(device)
  
    # if log_pshot: 
    #     if cfg.pktype == 'rsd': biasp[:, -3] = 10**biasp[:, -3]
    #     else: biasp[:, -2] = 10**biasp[:, -2]

    terms = [] 
    for m in models: # emulators 
        m_fn = m.interp(cosmop)  # interp function for each set of cosmo params 
        terms.append(np.array([f(k_obs) for f in m_fn])) 
        
    # theory pk 
    if fz_model is None: 
        p_pred = pt.compute_pk(biasp, k_obs, terms)
    else: 
        p_pred = pt_rsd.compute_pk_rsd(biasp, k_obs, terms, fz=fz_model.predict(cosmop))
        p_pred = np.concatenate([*p_pred], axis=-1)

    pdiff = p_obs - p_pred
    lp = -1/2*(pdiff @ cov_inv @ pdiff.T).diagonal()
    #lp = -0.5*np.sum((p_pred - p_obs)**2/cov, axis=-1)
        
    if np.isnan(lp).sum():
        raise ValueError("log prob is NaN")
    return lp


def log_prior(theta):
    '''
    total prior: flat prior on cosmo+hod params and physical bias priors 
    '''
    cphodp, biasp = theta[:, :-nbias], theta[:, -nbias:]
    lpr = prior.log_prob(torch.from_numpy(cphodp.astype(np.float32))).detach().numpy()   # make sure cp, hodp are in the range of training set 

    if nocounter:
        lpr += pt.bias_prior(biasp.T, nbar=nbar, partial=True) if cfg.pktype == 'real' else pt_rsd.bias_prior(biasp.T, nbar=nbar, partial=True)   # prior on stochastic terms from PT 
        biasp = biasp[:, :-3] if cfg.pktype == 'real' else biasp[:, :-7]    # discard the stochastic terms from bias list 
    #lpr += pt.bias_prior(biasp.T, nbar=nbar) if cfg.pktype == 'real' else pt_rsd.bias_prior(biasp.T, nbar=nbar)

    biasp,_ = sbitools.standardize(biasp, scaler=sweepdict_bias['scaler'], log_transform=False) 

    # NOTE: hodp might be standardized differently between the sbi and bias prior flow;
    # if so, need to correct for it here
    biasp = torch.from_numpy(biasp.astype(np.float32))
    if cosmo_cond and hod_cond: cphodp = torch.from_numpy(cphodp.astype(np.float32))
    elif cosmo_cond: cphodp = torch.from_numpy(cphodp[:, :5].astype(np.float32))
    elif hod_cond: cphodp = torch.from_numpy(cphodp[:, 5:].astype(np.float32))
    #logweights = np.log(1/nposterior)
    #lks = np.stack([logweights + p.potential_fn.likelihood_estimator.log_prob(biasp, cphodp).detach() for p in posteriors_bias], axis=0)
    #lk = torch.logsumexp(torch.from_numpy(lks), dim=0).detach().numpy()  # add over posteriors 
    #print("biasp shape : ", biasp.shape, cphodp.shape)
    #print(ensemble_bias.log_prob(biasp[0], cphodp[0], norm_posterior=False).detach().numpy().shape)
    lk = np.array([ensemble_bias.log_prob(biasp[i], cphodp[i], norm_posterior=False).detach().numpy() for i in range(len(biasp))]).flatten()
    lpr += lk

    # lpr += prior_bias.log_prob(biasp).detach().numpy()
    
    return lpr 

    
def log_like(theta, params_large, params_small): 
    '''
    small-scale + large-scale log likelihood 
    '''
    cphodp, biasp = theta[:, :-nbias], theta[:, -nbias:]
    cp, hodp = cphodp[:, :5], cphodp[:, 5:]
    
    data_large, kdata, cov_inv = params_large
    data_small, pk_cond = params_small
    
    # repeat conditioning for each set of params 
    conditioning = np.repeat(pk_cond.reshape(1, -1), cphodp.shape[0], axis=0).astype(np.float32)  
    cp_cond = np.concatenate([cphodp, conditioning], axis=-1)

    # get likelihoods
    lk_large = log_prob_large_vec(np.concatenate([cp, biasp], axis=-1), kdata, data_large, cov_inv)
    lk_small = log_prob_small(cp_cond, data_small)
    
    lp = lk_large + lk_small
    return lp
    

def log_prob(theta, params_large, params_small):
    '''
    log prob including priors and likelihood 
    '''

    lk = log_like(theta, params_large, params_small)
    # priors
    lpr = log_prior(theta)
    # total log prob
    lp = lk + lpr  #lk_large + lk_small + lpr
    return lp


print("shape large, small, cond : ", pk_large_data.shape, pk_small_data.shape, pk_cond.shape)
params_large = [pk_large_data, klarge, cov_inv]
params_small = [pk_small_data, pk_cond]


# Run it for emcee
if args.sampler == 'emcee': 
    ndim = 5+hod_params.shape[-1]+nbias
    nsteps, nwalkers = 20000, 2*ndim
    burn_in, thin = nsteps//5, 10
    
    # Initialize 
    cp0 = lhhod_params[idxsim]*np.random.normal(1, 0.05, size=(nwalkers, lhhod_params.shape[-1]))
    #cp0 = np.stack([prior.sample() for i in range(nwalkers)])
    # bias0 = (biases_sim[idxsim]*np.random.normal(1, 0.05, size=(nwalkers, nbias)))
    if hod_cond and cosmo_cond: cond = cp0
    elif hod_cond and not cosmo_cond: cond = cp0[:, 5:]
    else: cond = cp0[:, :5]
    samps_bias = [ensemble_bias.sample((1,), torch.from_numpy(cond[i:i+1]).float())[0].detach().numpy() for i in range(nwalkers)]
    samps_bias = np.array(samps_bias).reshape(nwalkers, -1)
    bias0 = sweepdict_bias['scaler'].inverse_transform(samps_bias) 

    #bias0 = pt.bias_prior_sample(nwalkers, nbar=nbar) if cfg.pktype == 'real' else pt_rsd.bias_prior_sample(nwalkers, nbar=nbar)
    #samps_bias = [posteriors_bias[0].potential_fn.likelihood_estimator.sample(1, torch.from_numpy(cp0[i:i+1]).float())[0].detach().numpy() for i in range(nwalkers)]
    
    #samps_bias = [ensemble_bias.sample((1,), torch.from_numpy(cp0[i:i+1]).float())[0].detach().numpy() for i in range(nwalkers)]
    #samps_bias = np.array(samps_bias).reshape(nwalkers, -1)
    #bias0 = sweepdict_bias['scaler'].inverse_transform(samps_bias) 
    
    if nocounter: 
        counter0 = pt.bias_prior_sample(nwalkers, nbar=nbar)[:,-3:] if cfg.pktype == 'real' else pt_rsd.bias_prior_sample(nwalkers, nbar=nbar)[:,-7:]
        bias0 = np.concatenate([bias0, counter0], axis=-1)
    # if log_pshot: 
    #     if cfg.pktype == 'rsd': bias0[:, -3] = np.log10(bias0[:, -3])
    #     else: bias0[:, -2] = np.log10(bias0[:, -2])
    theta0 = np.concatenate([cp0, bias0], axis=-1)
    print("initial sample shape : ", theta0.shape)
    print(f"Log prob at initialization : ", log_prob(theta0, params_large, params_small), flush=True)
    
    # sample 
    print('emcee it', flush=True)
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, vectorize=True, args=(params_large, params_small))
    start = time.time()
    sampler.run_mcmc(theta0, nsteps + burn_in, progress=True)
    print("Time taken : ", time.time()-start)
    samples = sampler.get_chain(flat=False, discard=burn_in, thin=thin)
    probs = sampler.get_log_prob(flat=False, discard=burn_in, thin=thin)
    
    infdata = az.convert_to_inference_data(np.swapaxes(samples, 0, 1))
    print(az.summary(infdata))
    
f_suffix = '_nocounter' if nocounter else ''
np.save(f"{save_path}LH{isim}hod{ihod}_flowpr{f_suffix}", samples)
np.save(f"{save_path}/LH{isim}hod{ihod}_prob_flowpr_{f_suffix}", probs)