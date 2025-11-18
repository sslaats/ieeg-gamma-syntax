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
from datetime import datetime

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

# map idx to model/subject
array_index = int(sys.argv[1])
array_splits = np.array_split(range(18*len(FEATURES_SPLIT)), len(SUBJECTS))
subject_dict = {SUB: ARR for SUB,ARR in zip(SUBJECTS, array_splits)}

for sub,arr in subject_dict.items():
    if array_index in arr:
        subject = sub
        model_idx = list(arr).index(array_index)
        
model = list(FEATURES_SPLIT.keys())[model_idx]
features = FEATURES_SPLIT[model]

with open(f'{LOG_PATH}/{subject}-fit-random-split-{model}-log.txt', 'w') as logfile:
    logfile.write(f'TRF fitting for subject {subject}, {model}\n')
    
    for band in bands:
        logfile.write(f'\nFitting in {band}...\n')
        
        # check if file exists
        if os.path.isfile(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl'):
            logfile.write(f'File exists, continuing to next band\n')
            
            # check when it was created
            tstamp = datetime.fromtimestamp(
                os.path.getctime(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl'))
            
            if tstamp.month >= 9:
                # this means the result was from september
                # we can keep those
                # otherwise, we must refit
                continue
        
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
        
        # load the alpha value from file
        best_alpha = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-alpha.npy')
        
        # 1000 random models
        randr2, randbetas = fit_random_trfs(range(1000), model, resultsdir, subject, band, alphamethod,
                                      best_alpha, features.copy(), epochs.copy(), feature_df, lags, info, fit_intercept)
       
        # save the output
        with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R2.pkl', 'wb') as f:
            pickle.dump(randr2, f)
            
        with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl', 'wb') as f:
            pickle.dump(randbetas, f)

        logfile.write(f'Saved TRFs and R-values for {model}_random in {band}\n')
         
             