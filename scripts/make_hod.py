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
from nbodykit.lab import FFTPower, ProjectedFFTPower
#
sys.path.append('../src/hod/')
import halos as Halos
import galaxies as Galaxies
import hodtools

parser = argparse.ArgumentParser(description='Process arguments for hod.')
parser.add_argument('--model', type=str, help='HOD model name')
parser.add_argument('--z', type=float, help='redshift')
parser.add_argument('--simtype', type=str, default='LHC', choices=['LHC', 'fiducial'], help='Type of simulations')
parser.add_argument('--finder', type=str, default='Rockstar', help='which halo finder')
parser.add_argument('--compensate', default=False, action='store_true')
parser.add_argument('--dk', type=float, default=1, help='dk factor to multiply to the fundamental freq of 1 Gpc/h box')
#default parameters
parser.add_argument('--nc', type=int, default=256, help='size of grid for simulation')
parser.add_argument('--id0', type=int, default=0, help='first quijote seed')
parser.add_argument('--id1', type=int, default=1, help='last quijote seed')
parser.add_argument('--nhod', type=int, default=10, help='number of HOD sims')
#HOD parameters
parser.add_argument('--seed', type=int, default=0, help='seed between 0-999')
parser.add_argument('--alpha', type=float, default=0.7, help='alpha, slope of satellites')
parser.add_argument('--satfrac', type=float, default=0.2, help='satellite fraction')
parser.add_argument('--nbar', type=float, default=0.0001, help='number density of galaxies')
parser.add_argument('--abscatter', type=float, default=0.2, help='scatter of zheng_ab')
parser.add_argument('--rewrite', action='store_true', help='rewrite files which already exist')
#directory name
parser.add_argument('--suffix', type=str, default="", help='suffix for parent folder with z and nnbar')
parser.add_argument('--suffix2', type=str, default="", help='suffix for subfolder with model name')
args = parser.parse_args()

print(args)

m_hod = args.model
zred = args.z
nbar = args.nbar
bs = 1000
dk = 2*np.pi/bs*args.dk


##
data_dir = f'/n/home02/gemzhang/Storage/quijote/hod_arrays/'
if args.simtype == 'fiducial': data_dir = data_dir + 'fiducial/'
#data_dir += f'z{int(zred*10):02d}-N{int(nbar/1e-4):04d}-{args.finder}/'
data_dir += f'z{int(zred*10):02d}-{args.finder}/'
if args.compensate: data_dir = data_dir[:-1] + '-compensated/' 
if args.suffix != "": data_dir = data_dir[:-1] + '-%s/'%args.suffix
os.makedirs(data_dir, exist_ok=True)

#model suffix
namescatter = ''
if args.abscatter != 0.2: namescatter = '-abs%d'%(args.abscatter*10)
if args.suffix2 != "": args.suffix2 =  "-" + args.suffix2
data_dir = data_dir + f'{args.model}{namescatter}{args.suffix2}/'
if args.dk != 1: data_dir = data_dir[:-1] + f'-dk{args.dk:n}/'
print(f"\nSave in data directory : {data_dir}\n", flush=True) 
os.makedirs(data_dir, exist_ok=True)


##Loop!
for isim in range(args.id0, args.id1):

    print('sim %i' % isim, flush=True)
    save_dir = data_dir + '%04d/'%isim
    os.makedirs(save_dir, exist_ok=True)        
    with open(save_dir + 'args.json', 'w') as fp:
        json.dump(vars(args), fp, indent=4, sort_keys=True)

        
    #Do not rerun the simulations already run
    if args.rewrite: do_hod = True
    else: do_hod = False
    if not os.path.isfile(save_dir + 'power_rsd.npy') : do_hod = True
    if not do_hod: continue

    
    # read in halo catalog
    if args.simtype == 'LHC': halos = Halos.Quijote_LHC_HR(isim, z=zred, finder=args.finder)
    else: halos = Halos.Quijote_fiducial_HR(isim, z=zred, finder=args.finder)
    halos.attrs['BoxSize'] = bs  # required for populate() calls later 

    
    halos = halos.sort('Mass', reverse=True)
    hmass = halos['Mass'].compute()
    print("Halo read. Mass: ", hmass, flush=True)
    hsize = hmass.shape[0]

    #Setup HOD
    #mcut, m1 = hodtools.setup_hod(halos, nbar=nbar, satfrac=args.satfrac, bs=bs, alpha_fid=args.alpha)
    thetas_hod = hodtools.sample_HOD_simbig(m_hod, args.nhod, seed=isim*9999+args.seed)

    #
    ps, ngals, gals, pmus, pells, hods = [], [], [], [], [], []
    ngals = []
    hfracs = []
    hodmodel, hod = None, None
    
    for i_hod in range(args.nhod): 
        print('  HOD %i' % i_hod, flush=True)
        
        # sample HOD
        iseed = args.seed+i_hod
        theta_hod = {k: v[i_hod] for k, v in thetas_hod.items()}
        '''
        if args.simtype == 'LHC': 
            theta_hod = hodtools.sample_conditional_HOD(m_hod, 
                                                        np.log10(mcut), 
                                                        m1=np.log10(m1), 
                                                        seed=isim*9999+iseed, 
                                                        ab_scatter=args.abscatter)
        else: 
            
            _hod = [13.68588638, 0.44303787, 13.71234768, 14.45322752, 0.65419288]
            theta_hod = {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}
            
            
            theta_hod = hodtools.sample_conditional_HOD(m_hod, 
                                                        np.log10(mcut), 
                                                        m1=np.log10(m1), 
                                                        seed=isim*9999+iseed, 
                                                        ab_scatter=args.abscatter)
        '''
            
        #hod = Galaxies.hodGalaxies(halos, theta_hod, seed=0, hod_model=m_hod)
        if hodmodel is None: 
            hodmodel = Galaxies.hodGalaxies_cache(halos, hod_model=m_hod)
            hod = halos.populate(hodmodel, seed=i_hod, **theta_hod)
        else:
            hod.repopulate(**theta_hod, seed=i_hod)
        
        #calculate some summary numbers on galaxy types
        #galsum = hodtools.galaxy_summary(hod, bs=bs, filename=save_dir+'gals_%i.json'%iseed)
        galsum = hodtools.galaxy_summary(hod, bs=bs, filename=None)
        #print(galsum)
        #ngals.append(galsum['number density'])
        mesh = hod.to_mesh(Nmesh=[args.nc, args.nc, args.nc], dtype='f8', compensated=args.compensate)
        hod['Position'] = hod['Position'] + hod['VelocityOffset']*[0,0,1]
        mesh_rsd = hod.to_mesh(Nmesh=[args.nc, args.nc, args.nc], dtype='f8', compensated=args.compensate)
        hod['Position'] = hod['Position'] - hod['VelocityOffset']*[0,0,1]
        
        k, p = hodtools.get_power(mesh, dk=dk)
        k_rsd, pmu, pell = hodtools.get_power_2d(mesh_rsd, Nmu=12, dk=dk)
        
        ps.append(p)
        pmus.append(pmu)
        pells.append(pell)
        gals.append([galsum['total'], galsum['centrals'], galsum['satellites']])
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
    np.save(save_dir + "gals", np.array(gals)) 
    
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
