'''

module to inferace with different N-body catalogs incl. Quijote 


'''
import os
import numpy as np 
import quijote as Quijote 
import nbodykit.lab as NBlab


def Quijote_fiducial_HR(i, z=1.0, finder='Rockstar'): 
    ''' Read halo catalog from the high resolution Quijote LHC. 


    Parameters
    ---------- 
    i : int 
        ith realization of the Quijote LHC simulations 

    z : float
        redshift of the halo catalog. Quijote halo catalogs are available at
        z = 0, 0.5, 1., 2., and 3.
    
    finder : str
             Halo finder, FoF or Rockstar
    

    Return
    ------
    cat : nbodykit.lab.HaloCatalog 
        Quijote HR LHC halo catalog  
    '''
    # directory that contains the Quijote fiducial HR
    if finder == 'FoF': halo_folder = "/n/home02/gemzhang/Storage/quijote/FoF/fiducial_HR/%d/"%i 
    elif finder == 'Rockstar': halo_folder = "/n/home02/gemzhang/Storage/quijote/Rockstar/fiducial_HR/%d/"%i

    # fiducial cosmoloty
    Om, Ob, h, ns, s8 = [0.3175, 0.049, 0.6711, 0.9624, 0.834]
    
    # read halo catalog 
    halos = Quijote.Halos(halo_folder, z, Om=Om, Ob=Ob, h=h, ns=ns, s8=s8, Mnu=0., finder=finder)
    return halos


def Quijote_LHC_HR(i, z=1.0, finder='Rockstar'): 
    ''' Read halo catalog from the high resolution Quijote LHC. 


    Parameters
    ---------- 
    i : int 
        ith realization of the Quijote LHC simulations 

    z : float
        redshift of the halo catalog. Quijote halo catalogs are available at
        z = 0, 0.5, 1., 2., and 3.
    
    finder : str
             Halo finder, FoF or Rockstar
    

    Return
    ------
    cat : nbodykit.lab.HaloCatalog 
        Quijote HR LHC halo catalog  
    '''
    # directory that contains the Quijote LHC HR
    #halo_folder = "/mnt/ceph/users/fvillaescusa/Quijote/Halos/FoF/latin_hypercube_nwLH/%d/"%i
    if finder == 'FoF': halo_folder = "/n/home02/gemzhang/Storage/quijote/FoF/latin_hypercube_HR/%d/"%i 
    elif finder == 'Rockstar': halo_folder = "/n/home02/gemzhang/Storage/quijote/Rockstar/latin_hypercube_HR/%d/"%i

    # look up cosmology of the LHC realization
    Om, Ob, h, ns, s8 = Quijote_LHC_cosmo(i)
    
    # read halo catalog 
    halos = Quijote.Halos(halo_folder, z, Om=Om, Ob=Ob, h=h, ns=ns, s8=s8, Mnu=0., finder=finder)
    return halos



def Quijote_LHC_cosmo(i): 
    ''' cosmology look up for LHC realization i at redshift z 

    outputs: Omega_m, Omega_l, h, ns, s8

    '''
    fcosmo = '/n/home02/gemzhang/repos/HySBI-galaxy/src/quijote_lhc_cosmo.txt'
    #fcosmo = 'quijote_lhc_cosmo.txt'
    # Omega_m, Omega_l, h, ns, s8
    cosmo = np.loadtxt(fcosmo, unpack=True, usecols=range(5)) 

    Om = cosmo[0][i]
    Ob = cosmo[1][i]
    h  = cosmo[2][i]
    ns = cosmo[3][i]
    s8 = cosmo[4][i]

    return Om, Ob, h, ns, s8
