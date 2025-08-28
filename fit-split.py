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
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import mean_absolute_error, r2_score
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

# load the features - not z-scored
feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses_split.csv')

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-2,40, num=50, base=2)
bands = ['gamma', 'delta', 'theta']

# script settings
save = True
enable_plotting = True
overwrite = False
alphamethod = 'R2'

# Fit the TRFs
subject = SUBJECTS[int(sys.argv[1])]
    
if not overwrite:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-fit-split-log.txt'):
        opening = "a"
    else:
        opening = "w"
        
else:
    opening = "w"

with open(f'{LOG_PATH}/{subject}-fit-split-log.txt', opening) as logfile:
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
            logfile.write(f'Fitting TRF for model {model}...\n')
            
            if not overwrite:
            
                # check if the file exists
                # only run if it doesn't exist yet
                if not os.path.isfile(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy'):
                                                                                    
                    ##########################################
                    ##### run the TRF for all the alphas  ####
                    ##########################################
                    all_betas = []
                    all_rvals = []  
                    all_mae = []
                    all_r2 = []
                                        
                    for i, test_epoch in enumerate(list(epochs)):        
                                           
                        # get the mean and standard deviation of the OTHER
                        # epochs
                        train_epochs = epochs.copy()
                        train_epochs = train_epochs.drop(i)
                        
                        ymean = np.mean(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1,keepdims=True)
                        ystd = np.std(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1, keepdims=True)
                        
                        xmean = feature_df.loc[feature_df['epoch'] != i][features].mean()
                        xstd = feature_df.loc[feature_df['epoch'] != i][features].std()
                        
                        del train_epochs
                                                                    
                        # set up the covariance matrix
                        XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
                        Xty = np.zeros((len(lags)*len(features) + int(fit_intercept), info['nchan']))
                        
                        for j, train_epoch in enumerate(list(epochs)):
                            if np.ndim(train_epoch) > 2:
                                train_epoch = np.squeeze(train_epoch)
                                
                             # set up lag matrix
                             # use the training mean and std to z-score
                            epoch_ft = np.array((feature_df.loc[feature_df['epoch'] == j, features] - xmean) / xstd)
                            
                            X = lag_matrix(epoch_ft, lags)
                            nan_rows = np.isnan(X.mean(1))
                            
                            # remove the NaN rows
                            X = X[~nan_rows]
                                                                            
                            nchan = np.shape(train_epoch)[0] # number of channels
                            
                            if fit_intercept:
                                X = np.hstack([np.ones((X.shape[0],1)),X])
                                
                            # z score using the training mean and std
                            y = ((train_epoch - ymean) / ystd).T
                            y = y[~nan_rows]
                                                        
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
                        #logfile.write(f"Done with epoch {i}! Predicting...\n")
                        
                        yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
                        
                        # calculate Pearson's R, R2, and MAE
                        r2_scores = [r2_score(ytest, yhat[i,:,:], multioutput='raw_values') for i,_ in enumerate(alpha)]
                        scores = np.asarray([np.diag(np.corrcoef(yhat[a, :, :], ytest, rowvar=False), k=info['nchan'])
                                             for a in range(len(alpha))])  # shape: alphas, channels
                        mae = np.asarray([mean_absolute_error(ytest, yhat[a,:,:], multioutput='raw_values') for a in range(len(alpha))]) # absolute error
                        
                        all_betas.append(betas)
                        all_rvals.append(scores)
                        all_mae.append(mae)
                        all_r2.append(r2_scores)
                                    
                    scores = np.asarray(all_rvals)
                    maes = np.asarray(all_mae)
                    r2scores = np.array(all_r2)
                        
                    # choose the best alpha value
                    if alphamethod == 'mae':
                        # average mean absolute error over sensors
                        mmaes = np.mean(maes, axis=-1)
                        peaks = mmaes.argmin(1)
                        
                        prevpeaks = peaks.copy()
                        
                        # drop all occurrences of 49
                        # this means there was no minimum in the distribution
                        peaks = peaks[np.where(peaks != 49)]
                        
                        if len(peaks) == 0:
                            logfile.write('There was no minimum for model {model} in {band} band. Aborting...')
                            continue
                            
                        alphaindex, occurs = mode(peaks)
                        
                        if occurs < 3:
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
                            
                            colors = sns.color_palette(palette='Set2', n_colors=mmaes.shape[0])
                            
                            # legend
                            legnames = []
                            
                            for i,fold in enumerate(list(range(mmaes.shape[0]))):
                                ax.plot(alpha, mmaes[i,:], color=colors[i])
                                
                                if prevpeaks[i] in peaks:
                                    clr = 'blue'
                                else:
                                    clr = 'cornflowerblue'
                                
                                ax.scatter(alpha[prevpeaks[i]], mmaes[i,prevpeaks[i]], color=clr, marker='*', zorder=2)
                                
                                legnames.append(str(i+1))
                                legnames.append(f'_{i+1}')
                                                    
                            ax.axvline(best_alpha, color='grey', ls='--', alpha=0.7, zorder=0)
                            ax.set_ylabel('Mean Absolute Error')
                            ax.set_xlabel('Lambda value')
                            ax.set_xmargin(0)
                            ax.set_title(f'Best alpha: {np.round(alpha[alphaindex],2)}, idx {alphaindex}')
                            plt.legend(legnames, title='fold', frameon=False)
                            
                            sns.despine()
                            plt.tight_layout()
                            
                            if save:
                                fig.savefig(f'{FIG_PATH}/{subject}-{band}-{model}-mae-alpha.svg')
                                
                        
                    elif alphamethod == 'R2':
                        # preferred method
                        logfile.write('Using coefficient of determination for alpha\n')
                        
                        # use r2
                        # get the maximum for each channel and each fold
                        max_vals = np.max(r2scores, axis=1)
                        max_idx = np.argmax(r2scores, axis=1)
                        
                        # remove all the sensors that never reach R2 > 0
                        # -- we do not want those to contribute to the regularisation
                        max_idx = [max_idx[i,:][max_vals[i,:] > 0] for i in list(range(max_idx.shape[0]))]
                        
                        # take the median of peaks in each fold
                        medians = [np.median(max_idx[i]) for i in list(range(len(max_idx)))]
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
                                
                           # plt.suptitle(f'Best alpha: {np.round(alpha[alphaindex],2)}, idx {alphaindex}',fontsize='x-large')
                            #sns.despine()
                            #plt.tight_layout()
                            
                            if save:
                                fig.savefig(f'{FIG_PATH}/{subject}-{band}-{model}-R2-alpha.svg')
                    
                    # now we get the scores and the TRF and store them
                    # take the betas for the best alpha
                    all_betas = np.asarray(all_betas)
                    savebetas = all_betas.copy()
                             
                    all_betas = all_betas[:,alphaindex,int(fit_intercept):,:] # int(fit_intercept) removes the intercept
                    
                    # get the mean over the stories for both betas and rvalues
                    coef = np.mean(all_betas, axis=0).reshape(len(lags), len(features), -1)
                    R_model = np.mean(scores[:,alphaindex,:], axis=0)
                    R2_model = np.mean(r2scores[:,alphaindex,:], axis=0)
                    
                    # turn into TRF model for saving
                    args = lags, info, features
                    TRF_model = TRF(coef, *args)
                    
                    if save:
                        
                        logfile.write('Storing results...\n')
                                        
                        with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-TRF.pkl', 'wb') as f:
                            pickle.dump(TRF_model, f)
                            
                        # store the reconstruction accuracies and the chosen alpha value
                     #   np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-R.npy', R_model)
                        np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-alpha.npy', best_alpha)
                        np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-{alphamethod}-R2', R2_model)
        
                        logfile.write(f'Saved TRFs and R-values for {model} in {band}\n')
                    
                
                else:
                    logfile.write(f'Model {model} in {band} exists. Continuing to permutations.\n')
                
                # fit the 1000 random models now
                logfile.write(f'Fitting 100 random models for model {model}...')
                
                # store the features from this model
                oldft = features.copy()
                
            
            all_rand_betas = []
       #     all_rand_rvals = []
            all_rand_r2 = []
            
            for rangi in range(100):
                
                rand_betas = []
        #        rand_rvals = []
                rand_r2 = []
                
                random_model = f'{model}_random_{rangi}'
                
                if not overwrite:
                    if os.path.isfile(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl'):
                        continue
            
                # get names for random features
                features = oldft.copy()[:-2]
                for ft in oldft[-2:]:
                    randft = ft.split('_')[:2] + ['random', str(rangi)]
                    features.append('_'.join(randft))
                    
                for i, test_epoch in enumerate(list(epochs)):        
                                       
                    # get the mean and standard deviation of the OTHER
                    # epochs
                    train_epochs = epochs.copy()
                    train_epochs = train_epochs.drop(i)
                    
                    ymean = np.mean(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1,keepdims=True)
                    ystd = np.std(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1, keepdims=True)
                    
                    xmean = feature_df.loc[feature_df['epoch'] != i][features].mean()
                    xstd = feature_df.loc[feature_df['epoch'] != i][features].std()
                    
                    del train_epochs
                                                                
                    # set up the covariance matrix
                    XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
                    Xty = np.zeros((len(lags)*len(features) + int(fit_intercept), info['nchan']))
                    
                    for j, train_epoch in enumerate(list(epochs)):
                        if np.ndim(train_epoch) > 2:
                            train_epoch = np.squeeze(train_epoch)
                            
                         # set up lag matrix
                         # use the training mean and std to z-score
                        epoch_ft = np.array((feature_df.loc[feature_df['epoch'] == j, features] - xmean) / xstd)
                        
                        X = lag_matrix(epoch_ft, lags)
                        nan_rows = np.isnan(X.mean(1))
                        
                        # remove the NaN rows
                        X = X[~nan_rows]
                                                                        
                        nchan = np.shape(train_epoch)[0] # number of channels
                        
                        if fit_intercept:
                            X = np.hstack([np.ones((X.shape[0],1)),X])
                            
                        # z score using the training mean and std
                        y = ((train_epoch - ymean) / ystd).T
                        y = y[~nan_rows]
                                                    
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
                    betas = (u @ np.diag(1/(s+best_alpha))) @ v @ Xty
    
                    yhat = Xtest @ betas # shape: len of (samples, channels)     
                    
                    # calculate Pearson's R, R2, and MAE
                    r2_scores = r2_score(ytest, yhat[:,:], multioutput='raw_values')
                    scores = np.diag(np.corrcoef(yhat[:, :], ytest, rowvar=False), k=info['nchan'])
                
                    rand_betas.append(betas)
          #          rand_rvals.append(scores)
                    rand_r2.append(r2_scores)
                
                # concatenate and take mean
       #         scores = np.asarray(rand_rvals) # epochs,sensors
        #        scores = np.mean(scores, axis=0)
                
                betas = np.asarray(rand_betas)
                coef = np.mean(betas[:, int(fit_intercept):, :],axis=0)
                coef = coef.reshape(len(lags), len(features), -1)
                
                R2_model = np.asarray(rand_r2) # epochs,sensors
                R2_model = np.mean(R2_model, axis=0)
                
                all_rand_betas.append(coef)
           #     all_rand_rvals.append(scores)
                all_rand_r2.append(R2_model)
                
            # save the output
            
       #     with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R.pkl', 'wb') as f:
        #        pickle.dump(all_rand_rvals, f)
                
            with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R2.pkl', 'wb') as f:
                pickle.dump(all_rand_r2, f)
                
            with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.pkl', 'wb') as f:
                pickle.dump(all_rand_betas, f)
                
            # save the output
          #  np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R.npy', allscores)
          #  np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-R2.npy', allR2_model)
          #  np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}_random-{alphamethod}-TRF.npy', allcoef)

            logfile.write(f'Saved TRFs and R-values for {model}_random in {band}\n')
             
             
             