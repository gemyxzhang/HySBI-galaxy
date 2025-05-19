import numpy as np
import os
import pickle
import yaml

# from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import torch

from sbi.inference import SNPE, SNLE_A #prepare_for_sbi, simulate_for_sbi
from sbi.utils.get_nn_models import posterior_nn, likelihood_nn
from sbi.utils.posterior_ensemble import NeuralPosteriorEnsemble
from sbi import utils
from collections import namedtuple
import torch.optim as optim
import yaml
from wandb import Api

api = Api()


def set_seed(seed: int = 0) -> None:
    '''
    set seed so that results are fully reproducible 
    '''
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False 
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed: {seed}") 
    
    
class Objectify(object):
    def __init__(self, *initial_data, **kwargs):
        for dictionary in initial_data:
            for key in dictionary:
                setattr(self, key, dictionary[key])
        for key in kwargs:
            setattr(self, key, kwargs[key])
###
def quijote_params():
    params = np.loadtxt('/n/home02/gemzhang/repos/HySBI-galaxy/src/quijote_lhc_cosmo.txt', unpack=True, usecols=range(5)).T 
    #params_fid = np.load('/mnt/ceph/users/cmodi/Quijote/params_fid.npy')
    #ndim = len(params_fid)
    cosmonames = r'$\Omega_m$,$\Omega_b$,$h$,$n_s$,$\sigma_8$'.split(",")
    return params, cosmonames

def hod_params(isim, hod_model='zheng07'): 
    keys = [r'$\log M_{\mathrm{min}}$', r'$\sigma_{\log M}$', r'$\log M_0$', r'$\log M_1$', r'$\alpha$', r'$A_{b0}$',
            r'$A_{b1}$',r'$\eta_{\mathrm{conc}}$', r'$\eta_{\text{cen}}$', r'$\eta_{\mathrm{sat}}$']
    hodp = np.load(f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z05-FoF-compensated-simbighod/{hod_model}/' + f'{isim:04d}/hodp.npy') 
    
    return hodp, keys[:hodp.shape[-1]]

###
def sbi_prior(params, offset=0.25, device='cpu', round=True):
    '''
    Generate priors for parameters of the simulation set with offset from min and max value
    '''
    if round:
        lower_bound, upper_bound = .1 * np.round(10 * params.min(0)) * (1-offset),\
                                      .1 * np.round(10 * params.max(0)) * (1+offset)
    else:
        lower_bound, upper_bound = params.min(axis=0) * (1-offset),\
                                      params.max(axis=0) * (1+offset)
    lower_bound, upper_bound = (torch.from_numpy(lower_bound.astype('float32')), 
                                torch.from_numpy(upper_bound.astype('float32')))
    prior = utils.BoxUniform(lower_bound, upper_bound, device=device)
    return prior

###
def quijote_prior(offset=0.25, device='cpu', round=True):
    '''
    Generate priors for parameters of the simulation set with offset from min and max value
    '''
    params = quijote_params()[0]
    return sbi_prior(params, offset, device, round)


###
# def test_train_split(x, y, train_size_frac=0.8, random_state=0, reshape=True):
#     '''
#     Split the data into test and training dataset
#     '''
#     train, test = train_test_split(np.arange(x.shape[0])[:, np.newaxis], 
#                                    train_size=train_size_frac, random_state=random_state)
#     data = namedtuple("data", ["trainx", "trainy", "testx", "testy"])
    
#     train_id = train.ravel()
#     test_id = test.ravel()
#     data.tidx = [train_id, test_id]
#     data.trainx = x[train_id]
#     data.testx =  x[test_id]
#     data.trainy = y[train_id]
#     data.testy = y[test_id]    
#     if reshape:
#         if len(data.trainx.shape) > 2:
#             nsim = data.trainx.shape[1] # assumes that features are on last axis
#             nfeats, nparams = data.trainx.shape[-1], data.trainy.shape[-1]
#             data.nsim, data.nfeatures, data.nparams = nsim, nfeats, nparams
#             data.trainx = data.trainx.reshape(-1, nfeats)
#             data.testx = data.testx.reshape(-1, nfeats)
#             data.trainy = data.trainy.reshape(-1, nparams)
#             data.testy = data.testy.reshape(-1, nparams)

#     return data


def split_index(idxpath, n, test_frac, seed):

    np.random.seed(seed)
    idx = np.random.permutation(np.arange(n))
    split = int((1-test_frac)*n)
    train = idx[:split]
    test = idx[split:]
    fname = f"N{n}-f{test_frac:0.2f}-S{seed}"
    np.save(f"{idxpath}train-{fname}", train)
    np.save(f"{idxpath}test-{fname}", test)
    print(f"Test-train splits saved at {idxpath}train-{fname}")
    return train, test 

    
def test_train_split(x, y, train_size_frac=0.8, random_state=0, counts=None, reshape=True, retindex=False):
    '''
    Split the data into test and training dataset
    '''

    idxpath = '/n/home02/gemzhang/repos/HySBI-galaxy/analysis/'
    n = len(counts) if counts is not None else x.shape[0]
    test_frac = 1 - train_size_frac
    fname = f"N{n}-f{test_frac:0.2f}-S{random_state}"

    try:
        print(f"Loading test-train split index from {idxpath}train-{fname}.npy")
        train_id = np.load(f"{idxpath}train-{fname}.npy")
        test_id = np.load(f"{idxpath}test-{fname}.npy")
        print("Successfully loaded")
        if retindex: return train_id, test_id
        
    except Exception as e:
        print("\nEXCEPTION occured in loading test_train_split")
        print(e)
        print("Generate splits now and save them")
        train_id, test_id = split_index(idxpath, n, test_frac, random_state)
 
    if counts is not None:
        mask_train, mask_test = np.array([False]*len(counts)), np.array([False]*len(counts))
        mask_train[train_id] = True
        mask_test[test_id] = True 
        train_id = np.repeat(mask_train, counts, axis=0)
        test_id = np.repeat(mask_test, counts, axis=0)

    data = namedtuple("data", ["trainx", "trainy", "testx", "testy"])
    data.tidx = [train_id, test_id]
    data.trainx = x[train_id]
    data.testx =  x[test_id]
    data.trainy = y[train_id]
    data.testy = y[test_id]    
    if reshape:
        if len(data.trainx.shape) > 2:
            nsim = data.trainx.shape[1] # assumes that features are on last axis
            nfeats, nparams = data.trainx.shape[-1], data.trainy.shape[-1]
            data.nsim, data.nfeatures, data.nparams = nsim, nfeats, nparams
            data.trainx = data.trainx.reshape(-1, nfeats)
            data.testx = data.testx.reshape(-1, nfeats)
            data.trainy = data.trainy.reshape(-1, nparams)
            data.testy = data.testy.reshape(-1, nparams)

    return data


###
def standardize(data, secondary=None, log_transform=True, scaler=None):
    '''
    Given a dataset, standardize by removing mean and scaling by standard deviation
    '''
    # scaler requires 2D array 
    shape = np.shape(data)
    if len(np.shape(data)) > 1: data = np.reshape(data, (np.shape(data)[0], -1)) # flattening other dimensions 
    else: data = data.reshape(1, -1)
        
    if log_transform:
        data = np.log10(data)
        if secondary is not None:
            secondary = np.log10(secondary)
    if scaler is None: 
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
    else: 
        data = scaler.transform(data)
    if secondary is not None:
        secondary = scaler.transform(secondary)
        data = data.reshape(shape)
        return data, secondary, scaler
    
    data = data.reshape(shape) # restore shape 
    return data, scaler


###
def minmax(data, log_transform=True, scaler=None):
    '''
    Given a dataset, standardize by removing mean and scaling by standard deviation
    '''
    # scaler requires 2D array 
    shape = np.shape(data)
    if len(np.shape(data)) > 2: data = np.reshape(data, (-1, np.shape(data)[-1])) # flattening other dimensions 
    
    if log_transform:
        data = np.log10(data)
    if scaler is None: 
        scaler = MinMaxScaler()
        data = scaler.fit_transform(data)
    else: 
        data = scaler.transform(data)
        
    data = data.reshape(shape) # restore shape 
    return data, scaler


###
def save_scaler(scaler, savepath, fname="scaler.pkl"):
    with open(os.path.join(savepath, fname), "wb") as handle:
        pickle.dump(scaler, handle)

def save_posterior(posterior, savepath):
    with open(savepath + "posterior.pkl", "wb") as handle:
        pickle.dump(posterior, handle)

def save_inference(inference, savepath):
    with open(savepath + "inference.pkl", "wb") as handle:
        pickle.dump(inference, handle)

def load_scaler(savepath, fname="scaler.pkl"):
    with open(os.path.join(savepath, fname), "rb") as handle:
        return pickle.load(handle)

def load_posterior(savepath):
    with open(savepath + "posterior.pkl", "rb") as handle:
        return pickle.load(handle)

def load_inference(savepath):
    with open(savepath + "inference.pkl", "rb") as handle:
        return pickle.load(handle)

def load_ensembleposterior(path, n=5): 
    sweepdict = setup_sweepdict(path)
    posteriors = [] 
    for j in range(n):
        name = sweepdict['names'][j]
        model_path = f"{path}/{sweepdict['sweepid']}/{name}/"
        posteriors.append(load_posterior(model_path))
    
    return NeuralPosteriorEnsemble(posteriors=posteriors)

def load_posteriors(path, n=5): 
    sweepdict = setup_sweepdict(path)
    posteriors = [] 
    for j in range(n):
        name = sweepdict['names'][j]
        model_path = f"{path}/{sweepdict['sweepid']}/{name}/"
        posteriors.append(load_posterior(model_path))
    
    return posteriors

###
def sbi(trainx, trainy, prior, alg, savepath=None, model_embed=torch.nn.Identity(),
        model='maf', nhidden=32, nlayers=5, nblocks=2,
        batch_size=128, lr=0.0005,
        validation_fraction=0.2, 
        retrain=False, summarize=False, verbose=True):
    '''
    if torch.cuda.is_available(): 
        device = 'cuda' 
        prior.to(device) 
    else: 
        device = 'cpu'
    '''
    if (savepath is not None) & (not retrain):
        try:
            print("Load an existing posterior model")
            posterior = load_posterior(savepath)
            inference = load_inference(savepath)
            if summarize:
                return posterior, inference, None
            else:
                return posterior

        except Exception as e:
            print("##Exception##\n", e)

    print("Training a new NF")


    
    if alg == 'snpe':
        print("With algorithm SNPE")
        density_estimator_build_fun = posterior_nn(model=model, \
                                               hidden_features=nhidden, \
                                               num_transforms=nlayers,
                                               num_blocks=nblocks,
                                               embedding_net=model_embed)
        inference = SNPE(prior=prior, density_estimator=density_estimator_build_fun)    
        
    elif alg == 'snle':
        print("With algorithm SNLE")
        density_estimator_build_fun = likelihood_nn(model=model, \
                                               hidden_features=nhidden, \
                                               num_transforms=nlayers,
                                               num_blocks=nblocks,
                                               embedding_net=model_embed)
        inference = SNLE_A(prior=prior, density_estimator=density_estimator_build_fun)
    else:
        print('Algorithm should be either snpe or snle')
        raise NotImplementedError
    
    inference.append_simulations(
        x = torch.from_numpy(trainx.astype('float32')), 
        theta = torch.from_numpy(trainy.astype('float32')), 
        )
    
    density_estimator = inference.train(training_batch_size=batch_size, 
                                        validation_fraction=validation_fraction, 
                                        learning_rate=lr,
                                        show_train_summary=verbose)
    
    posterior = inference.build_posterior(density_estimator)
    
    if savepath is not None:
        save_posterior(posterior, savepath)
        save_inference(inference, savepath)

    if summarize:
        # Log summary
        summary = {"train_log_probs":[], "validation_log_probs":[]}
        for i in range(len(inference.summary['training_log_probs'])):
            summary['train_log_probs'].append(inference.summary['training_log_probs'][i])
            summary['validation_log_probs'].append(inference.summary['validation_log_probs'][i])
        summary["best_validation_log_prob"] = inference.summary['best_validation_log_prob'][0]
        if savepath is not None:
            np.save(savepath + 'train_log_probs', summary['train_log_probs'])
            np.save(savepath + 'validation_log_probs', summary['validation_log_probs'])
            np.save(savepath + 'best_validation_log_prob', summary['best_validation_log_prob'])
        return posterior, inference, summary
    else:
        return posterior


#############
def analysis(cfgd, cfgm, features, params, counts=None, verbose=True):
    data = test_train_split(features, params, counts=counts, train_size_frac=cfgd.train_fraction)

    ### Standaradize
    scaler = None
    if cfgd.standardize:
        try:
            scaler = load_scaler(cfgd.analysis_path)
            data.trainx = standardize(data.trainx, scaler=scaler, log_transform=cfgd.logit)[0]
            data.testx = standardize(data.testx, scaler=scaler, log_transform=cfgd.logit)[0]
        except Exception as e: 
            print("EXCEPTION occured in loading scaler", e)
            print("Fitting for the scaler and saving it")
            data.trainx, data.testx, scaler = standardize(data.trainx, secondary=data.testx, log_transform=cfgd.logit)
            with open(cfgd.analysis_path + "scaler.pkl", "wb") as handle:
                pickle.dump(scaler, handle)

    ### SBI
    prior = sbi_prior(params.reshape(-1, params.shape[-1]), offset=cfgd.prior_offset)
    print("trainx and trainy shape : ", data.trainx.shape, data.trainy.shape)
    posterior, inference, summary = sbi(data.trainx, data.trainy, prior, \
                                        alg = cfgd.alg,
                                        model=cfgm.model,
                                        nlayers=cfgm.ntransforms,
                                        nhidden=cfgm.nhidden,
                                        nblocks=cfgm.nblocks,
                                        batch_size=cfgm.batch,
                                        lr=cfgm.lr,
                                        validation_fraction=cfgd.validation_fraction,
                                        savepath=cfgm.model_path,
                                        retrain=bool(cfgm.retrain),
                                        summarize=True,
                                        verbose=verbose)

    return data, posterior, inference, summary

    




def train(x, y, model, criterion, batch_size=32, niter=100, lr=1e-3, optimizer=None, nprint=20, scheduler=None):

    if optimizer is None: optimizer = optim.Adam(model.parameters(), lr=lr)
    if scheduler is not None: scheduler = scheduler(optimizer) 
    # in your training loop:
    losses = []
    for j in range(niter+1):
        optimizer.zero_grad()   # zero the gradient buffers
        idx = np.random.randint(0, x.shape[0], batch_size)
        inp = torch.tensor(x[idx], dtype=torch.float32)
        target = torch.tensor(y[idx], dtype=torch.float32)  # a dummy target, for example
        output = model(inp)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()    # Does the update
        losses.append(loss.detach().numpy())
        if (j*nprint)%niter == 0: print(j, losses[-1])
        if (scheduler is not None) & ((j * batch_size)%x.shape[0] == 0) : 
            #print('scheduel step ')
            scheduler.step()

    return losses, optimizer




def embed_data(x, model, batch=256, device='cuda'):
    em = []

    for i in range(x.shape[0]//batch + 1):
        em.append(model(torch.tensor(x[i*batch : (i+1)*batch], dtype=torch.float32).to(device)).detach().cpu().numpy())
        
    em = np.concatenate(em, axis=0)
    return em



def insert_sweep_name(path):
    if '%s' in path:
        dirname = '/'.join(path.split('/')[:-2])
    else:
        dirname = path
    print(f"In directory {dirname}")
    for root, dirs, files in os.walk(dirname):
        if 'tmp' in dirs: dirs.remove('tmp')
        if '.ipynb_checkpoints' in dirs: dirs.remove('.ipynb_checkpoints')
        if len(dirs) > 1 :
            print('More than 1 sweeps, abort!')
            raise 
        break
    print(f"Sweep found : {dirs[0]}")
    if '%s' in path:
        return path%dirs[0]
    else:
        return path + f'/{dirs[0]}/'


def setup_sweepdict(analysis_path, verbose=False):
    '''
    Load the sweep config and get the sweep id

    Args:
        analysis_path (str): path to the analysis directory
        verbose (bool): print the sweep id

    Returns:
        dict: dictionary containing sweep id, config, index of runs sorted by validation log prob, 
            scaler, names of runs, and cfg_dict
    '''
    args = {}
    args['analysis_path'] = analysis_path
    cfg_path = insert_sweep_name(analysis_path)
    # print(cfg_path)
    cfg_dict = yaml.load(open(f'{cfg_path}/sweep_config.yaml'), Loader=yaml.Loader)
    sweep_id = cfg_dict['sweep']['id']
    if verbose: print(f"Sweep id : {sweep_id}")

    for i in cfg_dict.keys():
        if isinstance(cfg_dict[i], dict): args.update(**cfg_dict[i])
        else: args.update({i:cfg_dict[i]})
    cfg = Objectify(**args)

    sweep = api.sweep(f'gzhang/hysbi/{sweep_id}')
    #sort in the order of validation log prob
    if verbose: print('Sorting runs by validation log prob')
    names, log_prob = [], []
    for run in sweep.runs:
        if run.state == 'finished':
            # print(run.name, run.summary['best_validation_log_prob'])
            try:
                model_path = run.summary['output_directory']
                names.append(run.name)
                log_prob.append(run.summary['best_validation_log_prob'])
            except Exception as e:
                print('Exception in checking state of run : ', e)
    idx = np.argsort(log_prob)[::-1]
    names = np.array(names)[idx]

    try: 
        scaler = load_scaler(cfg.analysis_path)
    except:
        scaler = None

    toret = {'sweepid':sweep_id, 'cfg':cfg, 'idx':idx, 'scaler':scaler, 'names':names, 'cfg_dict':cfg_dict}
    return toret
