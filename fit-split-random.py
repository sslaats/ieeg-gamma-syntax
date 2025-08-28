# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 14:55:41 2025

@author: slaats
"""
# %% load packages
import sys
import os
import numpy as np
import pandas as pd
import pickle
import scipy
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import mode
from joblib import Parallel, delayed
import itertools

# local modules
from ieegTRFs.config import *
from ieegTRFs.utils import lag_span, lag_matrix
from ieegTRFs.ieeg import TRF, fit_random_trfs

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# directories
datadir = f'{DATA_PATH}/derivatives/preprocessed'
resultsdir = RES_PATH

# load the features - not z-scored
feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses_split.csv')

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-2,40, num=50, base=2)
bands = ['nelson-gamma', 'delta', 'theta']

# script settings
save = True
enable_plotting = True
overwrite = False
alphamethod = 'R2'

# Fit the TRFs
subject = SUBJECTS[int(sys.argv[1])]
    
if not overwrite:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-fit-random-split-log.txt'):
        opening = "a"
    else:
        opening = "w"
        
else:
    opening = "w"

with open(f'{LOG_PATH}/{subject}-fit-random-split-log.txt', opening) as logfile:
    logfile.write(f'TRF fitting for subject: {subject}\n')
    
    for band in bands:
        logfile.write(f'\nFitting in {band}...\n')
        
        try:
            with open(f'{datadir}/{subject}-{band}-epochs.pkl', 'rb') as f:
                epochs = pickle.load(f)                    
                logfile.write(f'Epochs in {band} loaded\n')
                
        except FileNotFoundError:
            logfile.write('Epochs not found, continuing to next band...\n')
            continue
        
        #################################
        ### create folder for subject ###
        #################################
        if not os.path.isdir(f'{resultsdir}/{subject}'):
            os.mkdir(f'{resultsdir}/{subject}')
        else:
            pass
            
        # % TRF with crossvalidation
        info = epochs.info
        lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=info['sfreq'])
        
        # check if the epochs are 1 sample too long (gamma)
        epoch_length = len(np.array(feature_df.loc[feature_df['epoch'] == 0]))
        
        if epochs[0]._data.shape[-1] > epoch_length:
            logfile.write(f'Epoch too long, cropping by {epochs[0]._data.shape[-1]-epoch_length} samples...')
            epochs = epochs.crop(tmin=0, tmax=epoch_length/info['sfreq'], include_tmax=False)
                        
        # since the epochs are spaced in time, we apply baseline correction
        epochs = epochs.apply_baseline((None,None), verbose=False)
        
        ################################
        ##### loop over the models  ####
        ################################
        for model,features in reversed(FEATURES_SPLIT.items()):
            #logfile.write(f'Fitting random TRFs for model {model}...\n')
            
            # load the alpha value from file
            best_alpha = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-alpha.npy')
            
            # 1000 random models divided over 10 arrays
            # we parallelize by 10
            ranges = np.array_split(range(1000), 10)
            
            start = time()
            
            randresults = Parallel(n_jobs=10, prefer='threads')(delayed(fit_random_trfs)(
                rng, model, resultsdir, subject, band, alphamethod,
                best_alpha, features.copy(), epochs.copy(), feature_df, lags, info, fit_intercept
                ) for rng in ranges)
            
            end = time()
            
            dur = end-start
            
            # unwind the lists
            randr2 = [rr[0] for rr in randresults]
            randbetas = [rr[1] for rr in randresults]
            
            # flatten the lists
            all_rand_r2 = list(itertools.chain(*randr2))
            all_rand_betas = list(itertools.chain(*randbetas))
            
            # save the output
            with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R2.pkl', 'wb') as f:
                pickle.dump(all_rand_r2, f)
                
            with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl', 'wb') as f:
                pickle.dump(all_rand_betas, f)

            logfile.write(f'Saved TRFs and R-values for {model}_random in {band}\n')
             
             