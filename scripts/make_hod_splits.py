'''
Generate galaxy catalog conditioned on number density with setup HOD
'''
import warnings
warnings.filterwarnings("ignore", message="Some of the functionality*")
warnings.filterwarnings("ignore", message="Most of the functionality*")
warnings.filterwarnings("ignore", message="`astropy.cosmology.core.FLRW`*") 

import os, sys 
import numpy as np 
import argparse, json
#from pmesh.pm import ParticleMesh, RealField
from nbodykit.lab import FFTPower, ProjectedFFTPower, ArrayMesh
#
sys.path.append('../src/hod/')
import halos as Halos
import galaxies as Galaxies
import hodtools

parser = argparse.ArgumentParser(description='Process some integers.')
parser.add_argument('--model', type=str, help='HOD model name')
parser.add_argument('--z', type=float, help='redshift')
parser.add_argument('--finder', type=str, default='Rockstar', help='which halo finder')
parser.add_argument('--compensate', default=False, action='store_true')
#default parameters
parser.add_argument('--nc', type=int, default=256, help='size of grid for simulation')
parser.add_argument('--id0', type=int, default=0, help='first quijote seed')
parser.add_argument('--id1', type=int, default=1, help='last quijote seed')
parser.add_argument('--nhod', type=int, default=10, help='number of HOD sims')
parser.add_argument('--nsplits', type=int, default=2, help='number of splits per side of box for subboxes')
#HOD parameters
parser.add_argument('--seed', type=int, default=0, help='seed between 0-999')
parser.add_argument('--alpha', type=float, default=0.7, help='alpha, slope of satellites')
parser.add_argument('--satfrac', type=float, default=0.2, help='satellite fraction')
parser.add_argument('--nbar', type=float, default=0.0001, help='number density of galaxies')
parser.add_argument('--abscatter', type=float, default=0.2, help='scatter of zheng_ab')
parser.add_argument('--rewrite', default=False, action='store_true')
#directory name
parser.add_argument('--suffix', type=str, default="", help='suffix for parent folder with z and nbar')
parser.add_argument('--suffix2', type=str, default="", help='suffix for subfolder with model name')
args = parser.parse_args()

print(args)

m_hod = args.model
zred = args.z
nbar = args.nbar
bs = 1000
bs_sub = bs/args.nsplits
grid = args.nc 
sfac = args.nsplits

kmin, dk = 2*np.pi/bs_sub, 2*np.pi/bs_sub
#pm = ParticleMesh(Nmesh=[args.nc, args.nc, args.nc], BoxSize=bs, dtype='f8')

##
#data_dir = f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z{int(zred*10):02d}-N{int(nbar/1e-4):04d}-{args.finder}-splits{sfac}/'
data_dir = f'/n/home02/gemzhang/Storage/quijote/hod_arrays/z{int(zred*10):02d}-{args.finder}-splits{sfac}/'

if args.compensate: data_dir = data_dir[:-1] + '-compensated/'
if args.suffix != "": data_dir = data_dir[:-1] + '-%s/'%args.suffix
os.makedirs(data_dir, exist_ok=True)

#model suffix
namescatter = ''
if args.abscatter != 0.2: namescatter = '-abs%d'%(args.abscatter*10)
if args.suffix2 != "": args.suffix2 =  "-" + args.suffix2
data_dir = data_dir + f'{args.model}{namescatter}{args.suffix2}/'
print(f"\nSave in data directory : {data_dir}\n", flush=True) 
os.makedirs(data_dir, exist_ok=True)


##Loop!
for i_lhc in range(args.id0, args.id1):

    print('LHC %i' % i_lhc, flush=True)
    save_dir = data_dir + '%04d/'%i_lhc
    os.makedirs(save_dir, exist_ok=True)        
    with open(save_dir + 'args.json', 'w') as fp:
        json.dump(vars(args), fp, indent=4, sort_keys=True)

        
    #Do not rerun the simulations already run
    if args.rewrite: do_hod = True
    else: do_hod = False
    if not os.path.isfile(save_dir + 'power_rsd.npy') : do_hod = True
    if not do_hod: continue

    
    # read in halo catalog
    halos = Halos.Quijote_LHC_HR(i_lhc, z=zred, finder=args.finder)
    halos.attrs['BoxSize'] = bs  # required for populate() calls later 

    
    halos = halos.sort('Mass', reverse=True)
    hmass = halos['Mass'].compute()
    print("Halo read. Mass: ", hmass, flush=True)
    hsize = hmass.shape[0]

    #Setup HOD 
    #mcut, m1 = hodtools.setup_hod(halos, nbar=nbar, satfrac=args.satfrac, bs=bs, alpha_fid=args.alpha)
    thetas_hod = hodtools.sample_HOD_simbig(m_hod, args.nhod, seed=i_lhc*9999+args.seed, ab_scatter=args.abscatter)

    #
    ps, ngals, gals, pmus, pells, hods = [], [], [], [], [], []
    ngals = []
    hfracs = []
    
    hodmodel = None 
    
    for i_hod in range(args.nhod): 
        print('  HOD %i' % i_hod, flush=True)
        
        # sample HOD
        iseed = args.seed+i_hod
        theta_hod = {k: v[i_hod] for k, v in thetas_hod.items()}
        #theta_hod = hodtools.sample_conditional_HOD(m_hod, np.log10(mcut), m1=np.log10(m1), seed=i_lhc*9999+iseed, ab_scatter=args.abscatter)

        if hodmodel is None: 
            hodmodel = Galaxies.hodGalaxies_cache(halos, hod_model=m_hod)
            hod = halos.populate(hodmodel, seed=i_hod, **theta_hod)
        else:
            hod.repopulate(**theta_hod, seed=i_hod)
            
        mesh = hod.to_mesh(Nmesh=[grid, grid, grid], dtype='f8', compensated=args.compensate).compute()[...]  # full mesh 3D array
        hod['Position'] = hod['Position'] + hod['VelocityOffset']*[0,0,1]
        mesh_rsd = hod.to_mesh(Nmesh=[grid, grid, grid], dtype='f8', compensated=args.compensate).compute()[...]  
        hod['Position'] = hod['Position'] - hod['VelocityOffset']*[0,0,1]  # restore hod velocity 
        
        p, pmu, pell, gals_sub = [], [], [], [] 
        for i in range(sfac**3): 
            # select each sub volume 
            ii, ij, ik = i//(sfac**2), (i%(sfac**2))//sfac, i%sfac
            
            box = hodtools.cutbox(mesh, [ii,ij,ik], grid, sfac)
            box_rsd = hodtools.cutbox(mesh_rsd, [ii,ij,ik], grid, sfac)
            
            k, p_sub = hodtools.get_power(ArrayMesh(box, BoxSize=bs, compensated=args.compensate), kmin=kmin, dk=dk)
            k_rsd, pmu_sub, pell_sub = hodtools.get_power_2d(ArrayMesh(box_rsd, BoxSize=bs, compensated=args.compensate), kmin=kmin, dk=dk, Nmu=12)
            #galsum = hodtools.galaxy_summary(hod_sub, bs=bs_sub, filename=None)
        
            p.append(p_sub) 
            pmu.append(pmu_sub) 
            pell.append(pell_sub) 
            #gals_sub.append([galsum['total'], galsum['centrals'], galsum['satellites']])
            
        ps.append(p)
        pmus.append(pmu)
        pells.append(pell)
        #gals.append(gals_sub)
        hods.append([theta_hod[key] for key in theta_hod.keys()])

        #diagnostics to check what halo fraction is used.
        #mlims = [10**(hods[-1][0] - j*hods[-1][1]) for j in range(3)]
        #sigmin = (hods[-1][0] - np.log10(hmass[-1]))/hods[-1][1]
        #hfracs.append([(hmass > mlims[j]).sum()/hsize for j in range(3)] + [sigmin]) 
        #print(hfracs[-1])

        
    #
    np.save(save_dir + "k", np.array(k))
    np.save(save_dir + "k_rsd", np.array(k_rsd))
    np.save(save_dir + "power", np.array(ps).real)
    np.save(save_dir + "power_rsd", np.array(pmus).real)
    np.save(save_dir + "power_ell", np.array(pells).real)
    np.save(save_dir + "hodp", np.array(hods)) 
    #np.save(save_dir + "gals", np.array(gals)) 
    
    '''
    np.save(save_dir + "hfracs", np.array(hfracs)) 
    with open(save_dir + "gals.npy.meta", "w") as f:
        f.write( "\n".join(["Total", "Centrals", "Satellites"]))
    with open(save_dir + "hodp.npy.meta", "w") as f:
        f.write( "\n".join(theta_hod.keys()))
    with open(save_dir + "hfracs.npy.meta", "w") as f:
        f.write( "\n".join(["halo frac>Mmin", "halo frac>Mmin-1\sigma", "halo frac>Mmin-2\sigma", "sigma difference in logMmin & log(min halo mass)"]))
    '''

    #print("mean number denisty : ", np.mean(ngals))
