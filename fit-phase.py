# -*- coding: utf-8 -*-
"""
Created on Thu May 22 15:31:48 2025

@author: slaats
"""
import os
import sys
import pandas as pd
import numpy as np
import pickle
from scipy.stats import mode

# local modules
from ieegTRFs.config import *
from ieegTRFs.utils import lag_span, lag_matrix, complex_correlation
from ieegTRFs.ieeg import TRF

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# directories
datadir = f'{DATA_PATH}/derivatives/preprocessed'
resultsdir = RES_PATH

# load the features - not z-scored
feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses.csv')

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-20,40, num=50, base=2)
bands = ['delta-phase','theta-phase']

# script settings
save = True
enable_plotting = True
overwrite = True
alphamethod = 'R2'

# %% load the data
subject = SUBJECTS[int(sys.argv[1])]

# %%
if not overwrite:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-fit-phase-log.txt'):
        opening = "a"
    else:
        opening = "w"
        
else:
    opening = "w"

with open(f'{LOG_PATH}/{subject}-fit-phase-log.txt', opening) as logfile:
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

        # TRF with crossvalidation
        info = epochs.info
        lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=info['sfreq'])
         
        # take sin and cos of phase
        logfile.write('Taking sine and cosine components...')
        sin_phase = [np.sin(ep) for ep in epochs]
        cos_phase = [np.cos(ep) for ep in epochs]
        
        for model,features in FEATURES.items():
        
            # fit the TRFs
            all_betas_sin = []
            all_betas_cos = []   
            all_rvals = []
                                    
            for i, (test_sin, test_cos) in enumerate(zip(sin_phase, cos_phase)):  
                  
                # set up for both sin and cos
                test_sin = sin_phase[i]
                test_cos = cos_phase[i]
                                                            
                xmean = feature_df.loc[feature_df['epoch'] == i][features].mean()
                xstd = feature_df.loc[feature_df['epoch'] == i][features].std()
                                  
                # set up the covariance matrix
                XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
                Xty_sin = np.zeros((len(lags)*len(features) + int(fit_intercept), info['nchan']))
                Xty_cos = Xty_sin.copy()
                    
                for j, (train_sin, train_cos) in enumerate(zip(sin_phase, cos_phase)):
                        
                     # set up lag matrix
                     # use the training mean and std to z-score
                    epoch_ft = np.array((feature_df.loc[feature_df['epoch'] == j, features] - xmean) / xstd)
                    
                    X = lag_matrix(epoch_ft, lags)
                    nan_rows = np.isnan(X.mean(1))
                    
                    # remove the NaN rows
                    X = X[~nan_rows]
                                                                    
                    if fit_intercept:
                        X = np.hstack([np.ones((X.shape[0],1)),X])
                        
                    # remove the NaN rows
                    y_sin = train_sin.T[~nan_rows]
                    y_cos = train_cos.T[~nan_rows]
                                                
                    if j == i:
                        # we have created the test X
                        ytest_sin = y_sin.copy()
                        ytest_cos = y_cos.copy()
                        Xtest = X.copy()
                        
                    else:
                        XtX += X.T @ X
                        Xty_sin += X.T @ y_sin
                        Xty_cos += X.T @ y_cos
                         
                 # speed up computation for multiple alphas - compute TRFs
                u, s, v = np.linalg.svd(XtX, full_matrices=False) 
                
                # get the coefficients
                betas_sin = [(u @ np.diag(1/(s+a))) @ v @ Xty_sin for a in alpha] 
                betas_cos = [(u @ np.diag(1/(s+a))) @ v @ Xty_cos for a in alpha] 
                
                all_betas_sin.append(betas_sin)
                all_betas_cos.append(betas_cos)
                logfile.write(f"Done with epoch {i}! Predicting...\n")
                
                yhat_sin = Xtest @ betas_sin # shape: len of (alphas, samples, channels)   
                yhat_cos = Xtest @ betas_cos
                
                # calculate complex correlation (to use for lambda parameter)
                ytest = np.squeeze(epochs[i]._data).T
                ytest = ytest[~nan_rows]
                
                rvals = [complex_correlation(ytest, yhat_sin[i,:,:], yhat_cos[i,:,:]) for i,_ in enumerate(alpha)]
                all_rvals.append(rvals)
                
            # choose an alpha value
            r2scores = np.array(all_rvals)
    
            # use r2
            # get the maximum for each channel and each fold
            max_vals = np.max(r2scores, axis=1)
            max_idx = np.argmax(r2scores, axis=1)
    
            # remove all the sensors that never peak
            max_vals = [max_vals[i,:][max_idx[i,:] != 0] for i in list(range(max_idx.shape[0]))]
            max_idx = [max_idx[i,:][max_idx[i,:] != 0] for i in list(range(max_idx.shape[0]))]
        
            # take the median of peaks in each fold
            medians = [np.median(max_idx[i]) for i in list(range(len(max_idx)))]
            
            # then choose the median over the folds
            alphaindex = int(np.round(np.median(medians)))    
            best_alpha = alpha[alphaindex]
            
            logfile.write(f'Chosen alpha: {np.round(best_alpha, 4)}\n')
    
            if enable_plotting:
                
                # visualize it                   
                fig,ax=plt.subplots(ncols=r2scores.shape[0], figsize=(15,4), sharex=True,sharey=True)
                                        
                colors = sns.color_palette(palette='Set2', n_colors=r2scores.shape[0])
                for i,fold in enumerate(list(range(r2scores.shape[0]))):
                    ax[i].set_xscale('log')
                    ax[i].plot(alpha, r2scores[i,:,:], color=colors[i])
                    ax[i].set_title(f'Fold {i + 1}')
                    
                                        
                    ax[i].axvline(best_alpha, color='blue', ls='--', alpha=0.7, zorder=0)
                    ax[i].set_ylabel('$R^2$')
                    ax[i].set_xlabel('Lambda value')
                    ax[i].set_xmargin(0)
                
                plt.suptitle(f'Best alpha: {np.round(alpha[alphaindex],2)}, idx {alphaindex}',fontsize='x-large')
                                    
                if save:
                    fig.savefig(f'{FIG_PATH}/{subject}-{band}-{model}-R2-alpha.svg')
                    
            # now we get the scores and the TRF and store them
            # take the betas for the best alpha
            all_betas_sin = np.asarray(all_betas_sin)
            savebetas_sin = all_betas_sin.copy()
                     
            all_betas_sin = all_betas_sin[:,alphaindex,int(fit_intercept):,:] # int(fit_intercept) removes the intercept

            # get the mean over the stories for both betas and rvalues
            coef_sin = np.mean(all_betas_sin, axis=0).reshape(len(lags), len(features), -1)

            # take the betas for the best alpha
            all_betas_cos = np.asarray(all_betas_cos)
            savebetas_cos = all_betas_cos.copy()
                     
            all_betas_cos = all_betas_cos[:,alphaindex,int(fit_intercept):,:] # int(fit_intercept) removes the intercept

            # get the mean over the stories for both betas and rvalues
            coef_cos = np.mean(all_betas_cos, axis=0).reshape(len(lags), len(features), -1)

            # scores
            R2_model = np.mean(r2scores[:,alphaindex,:],axis=0)

            # now we combine the coefficients of sin and cos to get
            # phase angle and phase magnitude information
            beta_magnitudes = np.sqrt(coef_sin**2 + coef_cos**2)
            beta_angles = np.arctan2(coef_sin, coef_cos)

            # turn into TRF model for saving
            args = lags, info, features
            TRF_magnitudes = TRF(beta_magnitudes, *args)
            TRF_angles = TRF(beta_angles, *args)

            if save:
                
                logfile.write('Storing results...\n')
                                
                with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-TRF-angles.pkl', 'wb') as f:
                    pickle.dump(TRF_angles, f)
                    
                with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-TRF-magnitudes.pkl', 'wb') as f:
                    pickle.dump(TRF_magnitudes, f)
                   
                # store the reconstruction accuracies and the chosen alpha value
                np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-alpha.npy', best_alpha)
                np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-R2', R2_model)

                logfile.write(f'Saved TRFs and R-values for {model} in {band}\n')