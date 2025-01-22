import numpy as np
import json
#import tools
from nbodykit.lab import FFTPower
from skopt.sampler import Lhs



def setup_hod(halos, nbar=1e-4, satfrac=0.2, bs=1000, alpha_fid=0.7):
    if nbar != 0.:
        hmass = halos['Mass'].compute()
        numdhalos = hmass.size/bs**3
        numhalos_nbarf = int(nbar * bs**3 * (1-satfrac))
        print("Halo number density and halo fraction used : ",numdhalos/1e-4, numhalos_nbarf/hmass.size)
        #raise Exception if (numhalos_nbarf/hmass.size) # diagnostics if number of halos < number density
        #
        mcut = hmass[:numhalos_nbarf][-1]  # mass cutoff based on expected nbar 
        nsat = satfrac * nbar * bs**3   # total number of satellites in all halos 
        mdiff = (hmass - mcut + mcut*1e-3)[:numhalos_nbarf] ** alpha_fid   # 1e-3 avoids 0 at mcut 
        msum = mdiff.sum()/nsat
        m1 = msum**(1/alpha_fid)
        mcut = 10**(np.log10(mcut) + 0.1)  ##offset by log_sigma/2 to account for scatter
        print("mcut, M1 : ", np.log10(mcut), np.log10(m1))
    else: mcut, m1 = 10**13., 10**13.9
    return mcut, m1



def sample_HOD(m_hod): 
    ''' sample HOD value based on priors set by Parejko+(2013)
    '''
    if m_hod == 'zheng07':
        hod_min = np.array([13.2, 0.4, 13.1, 14., 0.7])
        dhod = np.array([0.15, 0.1, 0.4, 0.3, 0.4])
        _hod = hod_min + dhod * np.random.uniform(size=(5))
        return {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}
    elif m_hod == 'zheng07_ab': 
        hod_min = np.array([13.2, 0.4, 13.1, 14., 0.7])
        dhod = np.array([0.2, 0.1, 0.5, 0.4, 0.4])
        abias0 = np.clip(0.3*np.random.normal(), -1, 1)
        abias1 = np.clip(0.3*np.random.normal(), -1, 1)
        _hod = hod_min + dhod * np.random.uniform(size=(5))
        return {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4], 
                'mean_occupation_centrals_assembias_param1': abias0, 
                'mean_occupation_satellites_assembias_param1': abias1}
    else: 
        raise NotImplementedError 




def sample_conditional_HOD(m_hod, mcut, m1=None, seed=0, ab_scatter=0.2, clip=1.): 
    ''' sample HOD value based on priors set by Parejko+(2013)
    centrals: 0.5*[1+erf((\log M_h - \log M_cut)/\sigma)]
    satellites: ((M_h - M_0)/M_1)**\alpha
    '''
    np.random.seed(seed)
    m0 = mcut
    if m1 is None: m1 = mcut + 0.5
    hod = np.array([mcut, 0.4, m0, m1, 0.7])
    dhod = np.array([0.15, 0.1, 0.2, 0.3, 0.3])
    #dhod = np.array([0.2, 0.1, 0.5, 0.4, 0.4, 0.5, 0.5])
    _hod = hod + dhod * np.random.uniform(-1, 1, size=(5))
    theta_hod = {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}

    if m_hod == 'zheng07':
        return theta_hod

    elif m_hod == 'zheng07_ab_old': 
        hod_min_ab = np.array([0, 0])
        dhod_ab = np.array([0.5, 0.5])
        _hod_ab = hod_min_ab + dhod_ab * np.random.uniform(size=(2))
        theta_hod.update({'mean_occupation_centrals_assembias_param1' : _hod[0], 
                          'mean_occupation_satellites_assembias_param1': _hod[1],
                      })
        return theta_hod

    elif m_hod == 'zheng07_ab': 
        ab_0 = np.clip(ab_scatter*np.random.normal(), -1*clip, clip)
        ab_1 = np.clip(ab_scatter*np.random.normal(), -1*clip, clip)
        theta_hod.update({'mean_occupation_centrals_assembias_param1' :  ab_0,
                          'mean_occupation_satellites_assembias_param1': ab_1,
                      })
        return theta_hod

    elif m_hod == 'zheng07_velab': 
        ab_0 = np.clip(ab_scatter*np.random.normal(), -1*clip, clip)
        ab_1 = np.clip(ab_scatter*np.random.normal(), -1*clip, clip)
        conc = np.random.uniform(0.2, 2.0) #, size=1)
        eta_c = np.random.uniform(0., 0.7) #, size=1)
        eta_s = np.random.uniform(0.2, 2.0) #, size=1) 
        theta_hod.update({'mean_occupation_centrals_assembias_param1': ab_0, 
                          'mean_occupation_satellites_assembias_param1': ab_1, 
                          'conc_gal_bias.satellites' : conc,
                          'eta_vb.centrals' : eta_c,
                          'eta_vb.satellites' : eta_s,
                             })
        return theta_hod
    else:
        print("%s not implemented"%m_hod)
        raise NotImplementedError 



def sample_HOD_chang(): 
    ''' sample HOD value based on priors set by Parejko+(2013) as used by Chang initially
    'logMmin': 13.03, 
    'sigma_logM':0.38,
    'logM0': 13.27, 
    'logM1': 14.08, 
    'alpha': 0.76
    '''
    hod_fid = np.array([13.03, 0.38, 13.27, 14.08, 0.76])
    #hod_fid = np.array([_hod_fid['logMmin'], _hod_fid['sigma_logM'], _hod_fid['logM0'], _hod_fid['logM1'], _hod_fid['alpha']])
    dhod = 2*np.array([0.029, 0.06, 0.13, 0.06, 0.18])

    _hod = hod_fid + dhod * np.random.uniform(-0.5, 0.5, size=(5))

    return {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}



def sample_HOD_broad(m_hod, nhod, seed): 
    ''' sample HOD value in a LH in a broad range consistent with full cosmology LH
    '''
    if m_hod == 'zheng07':

        logMmin = [12.5, 13.3]
        sigma_logM = [0.3, 0.5]
        alpha = [0.3, 1.2]
        logM0 = [12.5, 13.3]
        logM1 = [13., 14.5]
        bounds = [logMmin, sigma_logM, logM0, logM1, alpha]
        _hod = np.array(Lhs().generate(bounds, nhod, random_state=seed))
        if nhod == 1: 
            _hod = _hod[0]
            return {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}
        return {'logMmin': _hod[:, 0], 'sigma_logM': _hod[:, 1], 'logM0': _hod[:, 2], 'logM1': _hod[:, 3], 'alpha': _hod[:, 4]}
    else: 
        raise NotImplementedError 


def sample_HOD_simbig(m_hod, nhod, seed, ab_scatter=0.2, clip=1.): 
    ''' sample HOD value following simbig analysis 2211.00660
    '''
    rng = np.random.default_rng(seed)

    logMmin = [12., 14.]
    sigma_logM = [0.1, 0.6]
    alpha = [0.0, 1.5]
    logM0 = [13., 15.]
    logM1 = [13., 15.]
    bounds = [logMmin, sigma_logM, logM0, logM1, alpha]
    _hod = np.array(Lhs().generate(bounds, nhod, random_state=seed))
    if nhod == 1: 
        _hod = _hod[0]
        theta_hod = {'logMmin': _hod[0], 'sigma_logM': _hod[1], 'logM0': _hod[2], 'logM1': _hod[3], 'alpha': _hod[4]}
    else: theta_hod = {'logMmin': _hod[:, 0], 'sigma_logM': _hod[:, 1], 'logM0': _hod[:, 2], 'logM1': _hod[:, 3], 'alpha': _hod[:, 4]}

    if m_hod == 'zheng07':
        return theta_hod 
    
    elif m_hod == 'zheng07_ab': 
        ab_0 = np.clip(ab_scatter*rng.normal(size=nhod), -1*clip, clip)
        ab_1 = np.clip(ab_scatter*rng.normal(size=nhod), -1*clip, clip)
        theta_hod.update({'mean_occupation_centrals_assembias_param1' :  ab_0,
                          'mean_occupation_satellites_assembias_param1': ab_1,
                      })
        return theta_hod

    elif m_hod == 'zheng07_velab': 
        ab_0 = np.clip(ab_scatter*rng.normal(size=nhod), -1*clip, clip)
        ab_1 = np.clip(ab_scatter*rng.normal(size=nhod), -1*clip, clip)
        conc = rng.uniform(0.2, 2.0, size=nhod)
        eta_c = rng.uniform(0., 0.7, size=nhod)
        eta_s = rng.uniform(0.2, 2.0, size=nhod) 
        theta_hod.update({'mean_occupation_centrals_assembias_param1': ab_0, 
                          'mean_occupation_satellites_assembias_param1': ab_1, 
                          'conc_gal_bias.satellites' : conc,
                          'eta_vb.centrals' : eta_c,
                          'eta_vb.satellites' : eta_s,
                             })
        return theta_hod
    else:
        print("%s not implemented"%m_hod)
        raise NotImplementedError 
    
        
def galaxy_summary(hod, bs, filename=None):
    gtype = hod['gal_type'].compute()
    galsum = {}
    galsum['total'], galsum['number density'] = gtype.size, gtype.size/bs**3
    galsum['centrals'] = np.unique(gtype, return_counts=True)[1][0]
    galsum['satellites'] = gtype.size - galsum['centrals']
    galsum['fsat'] = galsum['satellites']/galsum['total']
    if filename is not None:
        def _convert(o):
            if isinstance(o, np.generic): return int(o)  
            raise TypeError
        with open(filename, 'w') as fp:
            json.dump(galsum, fp, default=_convert, indent=4, sort_keys=True)
    return galsum


def cutbox(mesh, inds, grid, sfac):
    '''
    mesh: full box mesh 
    inds (len = 3): subbox index along x, y, z axes (ie subbox is at inds*grid//sfac in each direction of grid) 
    grid: number of grid points on each side of box 
    sfac: number of splits per side 
    
    '''
    ii, ij, ik = inds 
    # cut out subbox 
    subgrid = mesh[ii*grid//sfac:(ii+1)*grid//sfac, ij*grid//sfac:(ij+1)*grid//sfac, ik*grid//sfac:(ik+1)*grid//sfac]
    subgrid = subgrid/subgrid.mean() - 1 
    box = np.pad(subgrid, ((0, grid-grid//sfac), (0, grid-grid//sfac), (0, grid-grid//sfac)))  # pad rest of box with 0 
    
    return box 


def get_power(mesh, kmin=0.0, dk=None):

    ps = FFTPower(mesh, mode='1d', kmin=kmin, dk=dk).power.data 
    
    k, p = ps['k'], ps['power'].real
    return k, p



def get_power_rsdwedges(mesh, Nmu=10, kmin=0.0, dk=None):
    ps = FFTPower(mesh, mode='2d', Nmu=Nmu, kmin=kmin, dk=dk).power.data

    k, p = ps['k'], ps['power'].real[:, Nmu//2:]
    
    return k, p


    
def get_power_2d(mesh, Nmu=10, poles=[0, 2, 4], kmin=0.0, dk=None):
    ps = FFTPower(mesh, mode='2d', Nmu=Nmu, poles=poles, kmin=kmin, dk=dk)
    
    _, pmu = ps.power.data['k'], ps.power.data['power'].real[:, Nmu//2:]
    k = ps.poles.data['k']
    pell = np.array([ps.poles.data['power_%d'%i] for i in poles]).T
    return k, pmu, pell
