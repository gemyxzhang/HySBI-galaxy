import numpy as np
import sys, os 
import argparse
import torch 
from torch import nn
from sklearn.model_selection import train_test_split

sys.path.append('../src/')
from utils import BoltzNet, set_seed


parser = argparse.ArgumentParser(description='Arguments training emulators')
parser.add_argument('--seed', type=int, default=0, help='Random seed')
parser.add_argument('--pktype', type=str, default='real', choices=['real', 'rsd'], help='Type of pk to train on: real or rsd')
parser.add_argument('--nepochs', type=int, default=3000, help='Number of epochs')
parser.add_argument('--bs', type=int, default=40, help='Batch size')
parser.add_argument('--nhidden', type=int, default=500, help='Hidden dimension in MLP; 0 to use custom dims in .py file.')
parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
parser.add_argument('--rewrite', action='store_true', help='Rewrite existing files')
args = parser.parse_args()
print(args)

set_seed(args.seed)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# load expected pk values provided by Oliver 
if args.pktype == 'real':
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_real_bias_z05.npz')
elif args.pktype == 'rsd':
    dataset = np.load('/n/home02/gemzhang/Storage/quijote/eft_spectra_quijote_lh_rsd_bias_z05.npz')

k_arr = dataset['k_arr']
grid = dataset['emulator_grids']
fzs = dataset.get('fzs', None)

# load cosmo params for training 
cosmo_params = np.loadtxt('/n/home02/gemzhang/repos/HySBI-galaxy/src/quijote_lhc_cosmo.txt', unpack=True, usecols=range(5)).T 


# filter out nans
# true if there is nan in the pk array 
bools_grid = sum(dataset['emulator_grids'].T != dataset['emulator_grids'].T)  # nan != nan 
bools_persim = sum(bools_grid) 
print('Number of HL with some nan: {}'.format(len(bools_persim[bools_persim > 0])), flush=True)

# keep only sims without nans 
grid = grid[bools_persim == 0]
cosmo_params = cosmo_params[bools_persim == 0]
if fzs is not None: fzs = fzs[bools_persim == 0]

print('pk data shape after nan filtering: {}'.format(grid.shape), flush=True)
print('cosmo param shape after nan filtering: {}'.format(cosmo_params.shape), flush=True) 

# cut on k values 
condition_kcut = (k_arr > 1e-3) & (k_arr < 0.255) # (k_arr > 5e-3) & (k_arr < 0.255)
grid = grid[..., condition_kcut]
ktrain = k_arr[condition_kcut] 

print('pk data shape after k cuts: {}'.format(grid.shape), flush=True) 

if (args.nhidden > 0): 
    path_save = f'/n/home02/gemzhang/repos/HySBI-galaxy/networks/emulators/{args.pktype}/bs{args.bs}_nhid{args.nhidden}/k001to255' 
    nhids = [args.nhidden]*grid.shape[1]
else: 
    path_save = f'/n/home02/gemzhang/repos/HySBI-galaxy/networks/emulators/{args.pktype}/bs{args.bs}_nhidvary'
    nhids = [500, 300, 300, 300, 300, 300, 1000, 300]

print('hidden dims for each term: {}'.format(nhids), flush=True)
    
os.makedirs(path_save, exist_ok=True) 
print('save to path: {}'.format(path_save), flush=True)

np.save(path_save + '/k_emulators', ktrain) 

if (args.nhidden == 0): np.save(path_save + '/nhids', nhids)

# split data 
X_train, X_test, y_train, y_test = train_test_split(cosmo_params, grid, test_size=80, random_state=0)

# 
loc, scale = y_train.mean(axis=0), y_train.std(axis=0)
y_train = (y_train - loc)/scale
y_test = (y_test - loc)/scale

X_train = torch.from_numpy(X_train.astype(np.float32))
X_test = torch.from_numpy(X_test.astype(np.float32))
y_train = torch.from_numpy(y_train.astype(np.float32))
y_test = torch.from_numpy(y_test.astype(np.float32))

nepochs = args.nepochs
batch = args.bs

# train fz if rsd option 
if fzs is not None:
    path_temp = path_save + '/fz'

    if not args.rewrite and os.path.exists(path_temp + '/loss.npy'): 
        print('fz already trained', flush=True)
    else: 
        cp_train, cp_test, fz_train, fz_test = train_test_split(cosmo_params, fzs, test_size=80, random_state=0)
        loc_fz, scale_fz = fz_train.mean(), fz_train.std()
        fz_train = (fz_train - loc_fz)/scale_fz
        fz_test = (fz_test - loc_fz)/scale_fz

        cp_train = torch.from_numpy(cp_train.astype(np.float32))
        cp_test = torch.from_numpy(cp_test.astype(np.float32))
        fz_train = torch.from_numpy(fz_train.astype(np.float32)).unsqueeze(dim=1)
        fz_test = torch.from_numpy(fz_test.astype(np.float32)).unsqueeze(dim=1)

        print('fz', flush=True)
        model = BoltzNet(k=ktrain, d_in=5, d_out=1, nhidden=nhids[0], loc=loc_fz, scale=scale_fz, log_it=False).to(device)
        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
        losses, losses_val = [], []
        best_valloss, count = np.inf, 0

        model.train() 
        for epoch in range(nepochs):
            idxp = np.random.permutation(np.arange(len(X_train)))
            if epoch % 300 == 0: print(epoch, flush=True)
            for n in range(len(cp_train)//batch):
                idx = idxp[n*batch : (n+1)*batch]
                y_pred = model(cp_train[idx].to(device))
                loss = loss_fn(y_pred, fz_train[idx].to(device))
                losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad(): 
                loss_val = loss_fn(fz_test.to(device), model(cp_test.to(device)))
                losses_val.append(loss_val.item())
            
            if loss_val < best_valloss:
                best_valloss = loss_val
                count = 0
            else:
                count += 1
                if count == args.patience: 
                    print('Early stopping at epoch {}'.format(epoch), flush=True)
                    break

        os.makedirs(path_temp, exist_ok=True)
        np.save(path_temp + '/loss', losses)
        np.save(path_temp + '/loss_val', losses_val)
        model.save_model(path_temp)

# iterate through each term contributing to pk  
for i in range(grid.shape[1]): 
    path_temp = path_save + f'/term{i}'

    if not args.rewrite and os.path.exists(path_temp + '/loss.npy'): 
        print(f'term {i} already trained', flush=True)
        continue

    print(f'term {i}', flush=True) 
    Y = y_train[:, i, :]
    Y_test = y_test[:, i, :] 
    model = BoltzNet(k=ktrain, d_in=5, d_out=len(ktrain), nhidden=nhids[i], loc=loc[i], scale=scale[i], log_it=False).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)
    losses, losses_val = [], []
    best_valloss, count = np.inf, 0
    
    model.train() 
    for epoch in range(nepochs):
        idxp = np.random.permutation(np.arange(len(X_train)))
        if epoch % 300 == 0: print(epoch, flush=True)
        for n in range(len(X_train)//batch):
            idx = idxp[n*batch : (n+1)*batch]
            y_pred = model(X_train[idx].to(device))
            loss = loss_fn(y_pred, Y[idx].to(device))
            losses.append(loss.item())  # when using np.save, list of tensors gets saved like a numpy array 
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        model.eval() 
        with torch.no_grad(): 
            loss_val = loss_fn(Y_test.to(device), model(X_test.to(device)))
            losses_val.append(loss_val.item())
        # stop early when loss_val starts increasing
        if loss_val < best_valloss: 
            best_valloss = loss_val
            count = 0
        else:
            count += 1
            if count == args.patience: 
                print('Early stopping at epoch {}'.format(epoch), flush=True)
                break
        
        
    os.makedirs(path_temp, exist_ok=True)
    np.save(path_temp + '/loss', losses)
    np.save(path_temp + '/loss_val', losses_val)
    model.save_model(path_temp)