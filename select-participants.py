# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 13:42:54 2025

@author: slaats
"""

# %% load packages
import os
import numpy as np
import pandas as pd
import pickle
import scipy
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import mean_squared_error, mean_absolute_error

# local modules
from utils import lag_span, lag_matrix, FEATURES
from ieeg import TRF

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# %% suitable participants
participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']==hemi) &
                            (participants['language_dominance']==lang_dom)]

# %% directories
savedir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/preprocessed'
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results'

# load the features
lexfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')
lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(0,15, num=50, base=2) # 0, 15, 100, 2
bands = ['gamma', 'delta', 'theta']
sensitive_sensors = False
sensor_alpha = False
metric = 'MAE'
enable_plotting = True
split_epochs = False

# %% process and TRF
MODELS = []
RVALS = []

bad_subjects = []

for subject in suitable['participant_id'].values:
    
    if subject == 'sub-09':
        continue
    
    print(subject)
    fig,ax = plt.subplots()
    means = []
    
    for band_ix, band in enumerate(bands):
            
        try:
            with open(f'{savedir}/{subject}-{band}-epochs.pkl', 'rb') as f:
                epochs = pickle.load(f)
                
        except FileNotFoundError:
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
        lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=epochs.info['sfreq'])
        
        #######################################
        ##### sensitive participant test  #####
        #######################################
     
        # first: ONSET PREDICTOR ONLY. check which sensors are sensitive
        wo_betas = []
        wo_rvals = []
          
        for i, test_epoch in enumerate(list(epochs)):        
            # set up lists for training and testing data
            test = []
            x_train = []
            y_train = []
          
            # set up the covariance matrix
            XtX = np.zeros((len(lags) + int(fit_intercept), len(lags) + int(fit_intercept)))
            Xty = np.zeros((len(lags) + int(fit_intercept), epochs.info['nchan']))
            
            
            for j, train_epoch in enumerate(list(epochs)):
                
                N = np.shape(train_epoch)[-1] # number of samples
                nchan = np.shape(train_epoch)[0] # number of channels
                
                # optional: apply temporal smoothing
                # optional: z-score / scale
                y = scipy.stats.zscore(train_epoch, axis=1).T #np.squeeze((train_epoch-np.mean(train_epoch,axis=1,keepdims=True))/np.std(train_epoch,axis=1,keepdims=True)).T
                
                # set up lag matrix
                feats = lexfeat.loc[lexfeat['epoch'] == j]
                                
                # temporary zeros predictor
                wo = np.zeros((N))
                
                word_onset_as_index = np.array(np.round(feats['epochtime'].values * epochs.info['sfreq']), dtype=int)
                wo[word_onset_as_index] = 1
            
                X = lag_matrix(wo, lags)
                nan_rows = np.isnan(X.mean(1))
                
                y = y[~nan_rows]
                X = X[~nan_rows]
                
                if fit_intercept:
                    X = np.hstack([np.ones((X.shape[0],1)),X])
                        
                if j == i:
                    # we have created the test X
                    ytest = y.copy()
                    Xtest = X.copy()
                    
                else:                        
                    XtX += X.T @ X
                    Xty += X.T @ y
                     
            # no cross-validation, no regularization needed
            betas = np.linalg.inv(XtX) @ Xty        
            #print(f"Done with epoch {i}! Predicting...")
            
            yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
            scores = np.diag(np.corrcoef(yhat, ytest, rowvar=False), k=info['nchan'])
            
            wo_betas.append(betas)
            wo_rvals.append(scores)
            
        # average the betas and the scores across test epochs
        wo_betas = np.mean(np.asarray(wo_betas)[:, 1:, :], axis=0).reshape(len(lags), 1, nchan)
        wo_rvals = np.mean(np.asarray(wo_rvals), axis=0)
        ax.hist(wo_rvals, bins = np.linspace(-0.2, 0.6, num=50), alpha=0.6)
        #ax.axvline(np.mean(wo_rvals))
        
        means.append(np.mean(wo_rvals))
        
        ttest = scipy.stats.ttest_1samp(scores, 0)
        print(band, ttest[0], ttest[1])
        
        if ttest[0] < 0 and ttest[1] < 0.05:
            print(f'T-test for subject {subject} / {band} is significantly lower than 0')
        
            bad_subjects.append(subject)
        
        # view the results
        args = lags, info, ['onset']
        TRF_model = TRF(wo_betas, *args)
        #TRF_model.plot_all()
           
    ax.set_title(f'{subject} - means: {", ".join([str(np.round(m, decimals=3)) for m in means])}')
    
    ax.legend(bands)
    plt.show()
        
np.save(f'{resultsdir}/bads.npy', np.asarray(bad_subjects))
