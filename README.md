# HySBI-galaxy

## Requirements 
Create two virtual/conda environments: 
1. Up-to-date packages for analysis 
2. py38: Python 3.8 and below for installing [nbodykit](https://nbodykit.readthedocs.io/en/latest/#) 

## Analysis pipeline

### Prepare simulations for small-scale analysis: 

1. Download [Quijote LHC simulations](https://quijote-simulations.readthedocs.io/en/latest/index.html) halo catalogs 

2. Make HOD-based galaxy catalogs from the Quijote halo catalogs by running, for example, the following
   ```
   source activate py38
   cd scripts/
   python make_hod.py --model zheng07_velab --rewrite --z 0.5 --nhod 50 --finder FoF --id0 0 --id1 2000 --compensate
   ```
   At the same time, make galaxy catalogs for sub-volumes of the Quijote simulations by running: 
   ```
   python make_hod_splits.py --model zheng07_velab --rewrite --z 0.5 --nhod 50 --finder FoF --id0 0 --id1 2000 --compensate
   ```
   These scripts will save the power spectra and k arrays in each simulation subdirectory along with the HOD parameters. 
   
   Save the array of the number of k modes corresponding to the power spectra as `nmodes.npy` in the parent directory of sims for training the flow prior. Make sure there is a `k.npy` array in the 0000 simulation directory. 

   Make sure to double check the HOD parameters agree between the fullbox and subbox realizations agree, otherwise analysis scripts will throw an assert error. 

3. Fit for bias parameters at the field-level using HOD realizations 

4. Fit for counterterms and shot-noise terms using power spectra by running 
   ```
   python fit_bias_pk.py --partial --load_dir [path to parent directory of field-level bias fits] --id0 0 --id1 2000 --simtype LHC 
   ```
   or 
   ```
   python fit_bias_pk_rsd.py --partial --load_dir [path to parent directory of field-level bias fits] --id0 0 --id1 2000 --simtype LHC 
   ```

5. To get the matrix for correcting periodic boundary effects of sub-boxes, run 
   ```
   source activate py38 
   python make_Mpbc.py --fac 2 --seed_start 0 --n nseed --pktype rsd 
   ``` 

### Prepare PT for large-scale analysis: 

1. Run [CLASS-PT](https://github.com/Michalychforever/CLASS-PT) to get transfer function integrals from theory for various set of cosmology parameters 

2. Train emulators on these integrals by running the following 
   ```
   python train_emulator.py --nepochs 10000 --nhidden 500 --pktype real --rewrite --patience 7000
   ``` 

### Train normalizing flows and run analysis: 

1. Train flows to learn $p(x_S | \mathrm{cosmo, hod}, x_L)$ by running: 
   ```
   cd scripts/hybrid/
   python scheduler.py config_hybrid.yaml 
   ```
   Then run the command output from running `scheduler.py`. This should be run before step 2 so that a data scaler needed for step 2 is already in the directory. 

2. Train flows to learn $p(\mathrm{bias} | \mathrm{cosmo, hod})$ by running, for example, the following: 
   ```
   python learn_biasprior.py --cosmo_cond --hod_cond  --nruns 40 --ngalmin 2.5e5 --ngalmax 1e6 --field --pktype rsd --path [path to parent directory of field-level bias fits]
   ```

3. Sample from the posterior by running 
   ```
   python sample_hybrid_jointprior.py --field --isim 0  --ihod 0 --cfgfolder [subpath in the directory 'home path/networks/hybrid/'] --npos 10 --sampler 'emcee' --biasprior_folder [path to bias prior flows]
   ```