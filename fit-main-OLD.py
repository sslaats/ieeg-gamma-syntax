# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 14:55:41 2025

@author: slaats
"""
# %% load packages
import os
import numpy as np
import pandas as pd
import pickle
import scipy
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import mean_absolute_error 
from scipy.stats import mode

# local modules
from ieegTRFs.config import *
from ieegTRFs.utils import lag_span, lag_matrix
from ieegTRFs.ieeg import TRF

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# directories
datadir = f'{DATA_PATH}/derivatives/preprocessed'
resultsdir = RES_PATH

# load the features, join them
# load the features
lexfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')
lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]
del syntfeat

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-2,40, num=50, base=2)
bands = ['gamma', 'delta', 'theta']

# script settings
save = True
enable_plotting = True

# Fit the TRFs
MODELS = []
RVALS = []

for subject in SUBJECTS:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-fit-main-log.txt'):
        opening = "a"
    else:
        opening = "w"
    
    with open(f'{LOG_PATH}/{subject}-fit-main-log.txt', opening) as logfile:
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
                
            ################################
            ##### loop over the models  ####
            ################################
            for model,features in reversed(FEATURES.items()):
                logfile.write(f'Fitting TRF for model {model}...\n')
                
                # check if the file exists
                if os.path.isfile(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy'):
                    print(f'Model {model} in {band} band exists. Continuing to next model...\n')
                    logfile.write(f'Model {model} in {band} band exists. Continuing to next model...\n')
                    continue
                
                # lexical predictors for the actual analysis
                lexical = {feat: [] for feat in features}
                
                for i,epoch in enumerate(epochs):
                    feats = lexfeat.loc[lexfeat['epoch'] == i]
                    N = epoch.data.shape[-1]
                    nchan = epoch.data.shape[0]
                    
                    if 'envelope' in features:
                        # read speech envelope
                        # from file - for later
                        env = np.load(f'{STIM_PATH}/envelope-{i}.npy')
                        
                        # zscore the envelope
                        env = scipy.stats.zscore(env)
                        
                        if len(env) != N:
                            env = np.pad(env, (0,N-len(env)), 'constant')        
                            
                        lexical['envelope'].append(env)
                        
                    # temporary zeros predictor
                    tmp_wo = np.zeros((N))
                    
                    word_onset_as_index = np.array(np.round(feats['epochtime'].values * info['sfreq']), dtype=int)
                    win = scipy.signal.windows.gaussian(info['sfreq'], std=0.015*info['sfreq'])
                    
                    if 'onset' in features:
                        tmp_wo[word_onset_as_index] = 1
                        lexical['onset'].append(scipy.stats.zscore(np.apply_along_axis(np.convolve, 0, tmp_wo, win, 'same')))
                    
                    for ft in features:
                        if ft in ['envelope', 'onset']:
                            continue
                        
                        vals = feats[ft].values
                        #vals = scipy.stats.zscore(feats[ft].values)
                                        
                        tmp_ft = np.zeros((N))
                        tmp_ft[word_onset_as_index] = vals
                        
                        # temporal smoother for regularization together with speech envelope
                        tmp_ft = np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same')
                        
                        # now we zscore just like the envelope
                        tmp_ft = scipy.stats.zscore(tmp_ft)
                        lexical[ft].append(tmp_ft)
                                                
                ##########################################
                ##### run the TRF for all the alphas  ####
                ##########################################
                all_betas = []
                all_rvals = []  
                all_mae = []
                                    
                for i, test_epoch in enumerate(list(epochs)):        
                    # set up lists for training and testing data
                    test = []
                    x_train = []
                    y_train = []
                    
                    # set up the covariance matrix
                    XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
                    Xty = np.zeros((len(lags)*len(features) + int(fit_intercept), info['nchan']))
                    
                    for j, train_epoch in enumerate(list(epochs)):
                        N = np.shape(train_epoch)[-1] # number of samples
                        nchan = np.shape(train_epoch)[0] # number of channels
                        
                        # z score
                        y = scipy.stats.zscore(train_epoch, axis=1).T
     
                        # set up lag matrix
                        epoch_ft = np.vstack([pred[j] for pred in lexical.values()]).T
                        
                        X = lag_matrix(epoch_ft, lags)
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
                             
                     # speed up computation for multiple alphas - compute TRFs
                    u, s, v = np.linalg.svd(XtX, full_matrices=False) 
                    
                    # get the coefficients
                    betas = [(u @ np.diag(1/(s+a))) @ v @ Xty for a in alpha] 
                    logfile.write(f"Done with epoch {i}! Predicting...\n")
                    
                    yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
                    
                    # calculate the reconstruction accuracy and MAE
                    scores = np.asarray([np.diag(np.corrcoef(yhat[a, :, :], ytest, rowvar=False), k=info['nchan'])
                                         for a in range(len(alpha))])  # shape: alphas, channels
                    mae = np.asarray([mean_absolute_error(ytest, yhat[a,:,:], multioutput='raw_values') for a in range(len(alpha))]) # absolute error
                    
                    all_betas.append(betas)
                    all_rvals.append(scores)
                    all_mae.append(mae)
                                
                scores = np.asarray(all_rvals)
                maes = np.asarray(all_mae)
                    
                # choose the best alpha value
                # average mean absolute error over sensors
                mmaes = np.mean(maes, axis=-1)
                peaks = mmaes.argmin(1)
                alphaindex, occurs = mode(peaks)
                
                if occurs < 2:
                    logfile.write(f'Alphaindex {alphaindex} occurs only {occurs} times, taking median\n')
                    chosen_alphas = [alpha[peak] for peak in peaks]
                                        
                    # median, not mean
                    approximator = np.median(chosen_alphas)
                    
                    # find the nearest in the list of alphas
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                
                best_alpha = alpha[alphaindex]
                logfile.write(f'Chosen alpha: {np.round(best_alpha, 4)}\n')
                
                if enable_plotting:
                    
                    # visualize it                   
                    fig,ax=plt.subplots(figsize=(5,4))
                    ax.set_xscale('log')
                    
                    colors = sns.color_palette(palette='crest', n_colors=mmaes.shape[0])
                    
                    for i,fold in enumerate(list(range(mmaes.shape[0]))):
                        ax.plot(alpha, mmaes[i,:], color=colors[i])
                        ax.scatter(alpha[peaks[i]], mmaes[i,peaks[i]], color='orange', marker='*', zorder=2)
                                            
                    ax.axvline(best_alpha, color='orange', ls='--', zorder=0)
                    ax.set_ylabel('Mean Absolute Error')
                    ax.set_xlabel('Lambda value')
                    ax.set_xmargin(0)
                    ax.set_title(f'Result sensor weighting: {alphaindex}')
                    
                    sns.despine()
                    plt.tight_layout()
                    
                    if save:
                        fig.savefig(f'{FIG_PATH}/{subject}-{band}-{model}-mae-alpha.svg')
                
                # now we get the scores and the TRF and store them
                # take the betas for the best alpha
                all_betas = np.asarray(all_betas)
                savebetas = all_betas.copy()
                         
                all_betas = all_betas[:,alphaindex,int(fit_intercept):,:] # int(fit_intercept) removes the intercept
                
                # get the mean over the stories for both betas and rvalues
                coef = np.mean(all_betas, axis=0).reshape(len(lags), len(features), -1)
                R_model = np.mean(scores[:,alphaindex,:], axis=0)
                
                # turn into TRF model for saving
                args = lags, info, features
                TRF_model = TRF(coef, *args)
                
                if save:
                    
                    logfile.write('Storing results...\n')
                                    
                    with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-TRF.pkl', 'wb') as f:
                        pickle.dump(TRF_model, f)
                        
                    # store the reconstruction accuracies and the chosen alpha value
                    np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-R.npy', R_model)
                    np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy', best_alpha)

                    logfile.write(f'Saved TRFs and R-values for {model} in {band}\n')