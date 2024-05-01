import os 
import numpy as np
import argparse
from nbodykit.lab import FFTPower, ArrayMesh
from nbodykit.mockmaker import gaussian_real_fields, gaussian_complex_fields

parser = argparse.ArgumentParser(description='Process arguments.')
parser.add_argument('--fac', type=int, default=1, help='factor for multiplying fundamental k')
parser.add_argument('--grid', type=int, default=256, help='number of grid points per side of box')
parser.add_argument('--seed_start', type=int, default=0, help='starting seed')
parser.add_argument('--n', type=int, default=20, help='number of seeds to make matrix for')
parser.add_argument('--pktype', type=str, default='real', choices=['real', 'rsd'], help='type of power spectrum to use')
args = parser.parse_args()

####################################################

def compute_pk_out(pk_index, seed, kmax, fac=2):

    kmin, kF = 2*np.pi/BoxSize *fac, 2*np.pi/BoxSize *fac, 
    k1, k2 = kmin + kF*(pk_index), kmin + kF*(pk_index + 1)   # edges of k bin for given pk_index 
    klow, khigh = k1 - 1e-4, k2 - 1e-4  # klow < k1 < khigh < k2 

    # make k array with values [.., klow, k1, khigh, k2, ...] 
    if k2> kmax:
        print(f"Upper edge of the bin = {k2}, is greater than kmax = {kmax}")
        raise 
    if klow >= kmin:        
        k_arr = list(np.arange(kmin, klow, kF)) + [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    else:    
        print('klow < kmin')
        k_arr = [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    
    k_arr = np.asarray(k_arr)
    pk_arr = np.zeros_like(k_arr)
    pk_arr[(k_arr>klow) & (k_arr<k2)] = 1.    # set k1, khigh bins to 1 and others to 0 

    # full vol mesh 
    mesh = ArrayMesh(np.zeros([grid, grid, grid]).astype(np.float32)*0., BoxSize)
    ipk = lambda x: np.interp(x, k_arr, pk_arr)
    density_r = gaussian_real_fields(mesh.pm, ipk, seed + pk_index*123, unitary_amplitude=True)[0]     
    density_r = density_r[...]
    
    # Now cut this down and zero-pad it, remove mean
    density_cut = density_r*filt
    density_cut -= np.mean(density_cut)
    density_cut *= filt 
    
    # subvol pk 
    Pk = FFTPower(ArrayMesh(density_cut.astype(np.float32), BoxSize), mode='1d', kmin=kmin, dk=kF).power
    k_out = Pk['k']
    Pk_out = Pk['power'].real
    Nmodes = Pk['modes']
    
    return k_arr, pk_arr, k_out[k_out<kmax], Pk_out[k_out<kmax]


def compute_pk_out_rsd_cob(pk_index, seed, ell, kmax, fac=2):
    
    kmin, kF = 2*np.pi/BoxSize *fac, 2*np.pi/BoxSize *fac, 
    k1, k2 = kmin + kF*(pk_index), kmin + kF*(pk_index + 1)   # edges of k bin for given pk_index 
    klow, khigh = k1 - 1e-4, k2 - 1e-4  # klow < k1 < khigh < k2 
    
    # make k array with values [.., klow, k1, khigh, k2, ...] 
    if k2> kmax:
        print(f"Upper edge of the bin = {k2}, is greater than kmax = {kmax}")
        raise 
    if klow >= kmin:        
        k_arr = list(np.arange(kmin, klow, kF)) + [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    else:    
        print('klow < kmin')
        k_arr = [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    
    k_arr = np.asarray(k_arr)
    pk_arr = np.zeros_like(k_arr)
    pk_arr[(k_arr>klow) & (k_arr<k2)] = 1.    # set k1, khigh bins to 1 and others to 0 

    # full vol mesh 
    mesh = ArrayMesh(np.zeros([grid, grid, grid]).astype(np.float32)*0., BoxSize)
    ipk = lambda x: np.interp(x, k_arr, pk_arr)
    density_r = gaussian_complex_fields(mesh.pm, ipk, seed + pk_index*123, unitary_amplitude=True)[0]     
    
    k1,k2,k3 = density_r.slabs.optx
    mu = k3/np.sqrt(k1**2+k2**2+k3**2)
    mu[0,0,0] = 0. 
    
    # Now cut this down and zero-pad it
    density_cut = (mu**(ell//2)*density_r).c2r()*filt
    density_cut -= np.mean(density_cut)
    density_cut *= filt 
    
    # subvol pk 
    Pk = FFTPower(density_cut, mode='2d', poles=[0,2,4], kmin=kmin, dk=kF)
    k_out = Pk.poles.data['k']
    Pk_out = np.array([Pk.poles.data['power_%d'%i].real for i in [0,2,4]]).T
    
    return k_arr, pk_arr, k_out[k_out<kmax], Pk_out[k_out<kmax]


def compute_pk_out_rsd(pk_index, seed, ell, kmax, fac=2):
    
    kmin, kF = 2*np.pi/BoxSize *fac, 2*np.pi/BoxSize *fac, 
    k1, k2 = kmin + kF*(pk_index), kmin + kF*(pk_index + 1)   # edges of k bin for given pk_index 
    klow, khigh = k1 - 1e-4, k2 - 1e-4  # klow < k1 < khigh < k2 
    
    # make k array with values [.., klow, k1, khigh, k2, ...] 
    if k2> kmax:
        print(f"Upper edge of the bin = {k2}, is greater than kmax = {kmax}")
        raise 
    if klow >= kmin:        
        k_arr = list(np.arange(kmin, klow, kF)) + [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    else:    
        print('klow < kmin')
        k_arr = [klow, k1, khigh] +list(np.arange(k2, kmax, kF))
    
    k_arr = np.asarray(k_arr)
    pk_arr = np.zeros_like(k_arr)
    pk_arr[(k_arr>klow) & (k_arr<k2)] = 1.    # set k1, khigh bins to 1 and others to 0 

    # full vol mesh 
    mesh = ArrayMesh(np.zeros([grid, grid, grid]).astype(np.float32)*0., BoxSize)
    ipk = lambda x: np.interp(x, k_arr, pk_arr)
    density_r = gaussian_complex_fields(mesh.pm, ipk, seed + pk_index*123, unitary_amplitude=True)[0]     
    
    k1,k2,k3 = density_r.slabs.optx
    mu = k3/np.sqrt(k1**2+k2**2+k3**2)
    mu[0,0,0] = 0. 
    
    # subvol pk 
    Pk0 = FFTPower(density_r.c2r()*filt, mode='2d', poles=[0,2,4], kmin=kmin, dk=kF)
    k_out = Pk0.poles.data['k']
    #Pk_out = np.array([Pk.poles.data['power_%d'%i].real for i in [0,2,4]]).T
    Pk_out = [] 
    if ell == 0: 
        for i in [0, 2, 4]: 
            Pk_out.append(Pk0.poles.data['power_%d'%i].real)
    elif ell == 2:
        # Now cut this down and zero-pad it, remove mean
        density_cut = (mu*density_r).c2r()*filt
        density_cut -= np.mean(density_cut)
        density_cut *= filt 
        Pk2 = FFTPower(density_cut, mode='2d', poles=[0,2,4], kmin=kmin, dk=kF)
        for i in [0, 2, 4]: 
            Pk_out.append(1/2*(3*Pk2.poles.data['power_%d'%i].real - Pk0.poles.data['power_%d'%i].real))
    elif ell == 4: 
        density_cut = (mu*density_r).c2r()*filt
        density_cut -= np.mean(density_cut)
        density_cut *= filt 
        Pk2 = FFTPower(density_cut, mode='2d', poles=[0,2,4], kmin=kmin, dk=kF)
        
        density_cut2 = (mu**2*density_r).c2r()*filt
        density_cut2 -= np.mean(density_cut2)
        density_cut2 *= filt 
        Pk4 = FFTPower(density_cut2, mode='2d', poles=[0,2,4], kmin=kmin, dk=kF)

        for i in [0, 2, 4]: 
            Pk_out.append(1/8*(35*Pk4.poles.data['power_%d'%i].real \
                               -30*Pk2.poles.data['power_%d'%i].real \
                               + 3*Pk0.poles.data['power_%d'%i].real))
    Pk_out = np.array(Pk_out).T 
    
    return k_arr, pk_arr, k_out[k_out<kmax], Pk_out[k_out<kmax]

####################################################


fac = args.fac 
grid = args.grid    #grid size
BoxSize = 1000.0 #Mpc/h

# Define fundamental and Nyquist modes
kF =  2*np.pi/BoxSize
dk, kmin = kF, kF
kN = grid * kF

save_path = f"/n/home02/gemzhang/repos/HySBI-galaxy/analysis/"
save_path += f'PBC_matrix_f{fac}_kmin{kmin:.4f}dk{dk:.4f}/' if args.pktype == 'real' else f'PBC_matrix_rsd_f{fac}_kmin{kmin:.4f}dk{dk:.4f}/'
os.makedirs(save_path, exist_ok=True)
print(f"Saving matrices to {save_path}", flush=True)

mesh = ArrayMesh(np.zeros([grid, grid, grid]).astype(np.float32)*0., BoxSize)
msize = FFTPower(mesh, mode='1d', kmin=kmin*fac, dk=kF*fac).power['k'].size
if args.pktype == 'rsd': size_per_l = msize; msize *= 3 
print("Expected shape of matrix : ", msize, flush=True)


## Compute mask for subbox (vol elements in subbox are set to 1 and 0 otherwise)
x_arr = np.arange(grid)
filt1d = np.empty(grid)
filt1d[x_arr >= grid//2] = 0.
filt1d[x_arr< grid//2] = 1.
filt = np.asarray(np.meshgrid(*[filt1d for _ in range(3)])).prod(axis=0)
assert filt.sum() == grid**3/8

Pk_mat = np.zeros((msize, msize))

for seed in range(args.seed_start, args.seed_start + args.n): 
    print("Using seed %d"%seed, flush=True)
    if args.pktype == 'real': 
        for index in range(msize): 
            if index % 10 == 0: print(f"for index : {index}", flush=True)
            Pk_mat[index] = compute_pk_out(index, seed, kmax=kN, fac=fac)[-1]

    elif args.pktype == 'rsd':
        for l in [0, 2, 4]: 
            for index in range(size_per_l):
                if index % 10 == 0: print(f"for index : {index}", flush=True)
                Pk_mat[size_per_l*l//2+index] = compute_pk_out_rsd(index, seed, ell=l, kmax=kN, fac=fac)[-1].T.flatten()

    np.save(f'{save_path}/M{seed}', Pk_mat)