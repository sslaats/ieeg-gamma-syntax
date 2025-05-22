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
from sklearn.metrics import r2_score
from scipy.stats import mode
import mne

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
feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses.csv')

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-2,40, num=50, base=2)
bands = ['gamma', 'delta', 'theta']
tolerance = 0.01 # 1% of the max correlation
quantile = 10

# script settings
save = True
enable_plotting = True
overwrite = True

# Fit the TRFs
MODELS = []
RVALS = []

for subject in SUBJECTS:
    
    if not overwrite:
        
        if os.path.isfile(f'{LOG_PATH}/{subject}-fit-main-log.txt'):
            opening = "a"
        else:
            opening = "w"
            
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
            
            # check if the epochs are 1 sample too long (gamma)
            epoch_length = len(np.array(feature_df.loc[feature_df['epoch'] == 0, features]))
            
            if epochs[0]._data.shape[-1] > epoch_length:
                logfile.write(f'Epoch too long, cropping by {epochs[0]._data.shape[-1]-epoch_length} samples...')
                epochs = epochs.crop(tmin=0, tmax=epoch_length/info['sfreq'], include_tmax=False)
                            
            # since the epochs are spaced in time, we apply baseline correction
            epochs = epochs.apply_baseline((None,None), verbose=False)
            
            ################################
            ##### loop over the models  ####
            ################################
            for model,features in reversed(FEATURES.items()):
                logfile.write(f'Fitting TRF for model {model}...\n')
                
                if not overwrite:
                
                    # check if the file exists
                    if os.path.isfile(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy'):
                        print(f'Model {model} in {band} band exists. Continuing to next model...\n')
                        logfile.write(f'Model {model} in {band} band exists. Continuing to next model...\n')
                        continue
                                                                    
                ##########################################
                ##### run the TRF for all the alphas  ####
                ##########################################
                all_betas = []
                all_rvals = []  
                all_mae = []
                all_r2 = []
                                    
                for i, test_epoch in enumerate(list(epochs)):        
                    # set up lists for training and testing data
                    test = []
                    x_train = []
                    y_train = []
                                        
                    # get the mean and standard deviation of the OTHER
                    # epochs
                    train_epochs = epochs.copy()
                    train_epochs = train_epochs.drop(i)
                    
                    ymean = np.mean(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1,keepdims=True)
                    ystd = np.std(np.concatenate([np.squeeze(ep.data) for ep in train_epochs],axis=1),axis=-1, keepdims=True)
                    
                    xmean = feature_df.loc[feature_df['epoch'] == i][features].mean()
                    xstd = feature_df.loc[feature_df['epoch'] == i][features].std()
                    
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
                                                                        
                      #  N = np.shape(train_epoch)[-1] # number of samples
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
                    
                    # calculate coefficient of determination
                    r2_scores = [r2_score(ytest, yhat[i,:,:], multioutput='raw_values') for i,_ in enumerate(alpha)]
                    
                    # calculate the reconstruction accuracy and MAE
                    scores = np.asarray([np.diag(np.corrcoef(yhat[a, :, :], ytest, rowvar=False), k=info['nchan'])
                                         for a in range(len(alpha))])  # shape: alphas, channels
                    mae = np.asarray([mean_absolute_error(ytest, yhat[a,:,:], multioutput='raw_values') for a in range(len(alpha))]) # absolute error
                    
                    all_betas.append(betas)
                    all_rvals.append(scores)
                    all_mae.append(mae)
                    all_r2.append(r2_scores)
                                
                scores = np.asarray(all_rvals)
                maes = np.asarray(all_mae)
                
                # use r2
                r2scores = np.array(all_r2)
                
                # get the maximum for each channel and each fold
                max_vals = np.max(r2scores, axis=1)
                max_idx = np.argmax(r2scores, axis=1)
                
                # remove all the sensors that never reach R2 > 0
                # -- we do not want those to contribute to the regularisation
                max_idx = [max_idx[i,:][max_vals[i,:] > 0] for i in list(range(max_idx.shape[0]))]
                
                # take the median of peaks in each fold
                medians = [np.median(max_idx[i]) for i in list(range(len(max_idx)))]
                r2_alpha_idx = np.round(np.median(medians))
                

                
                for fold in list(range(r2scores.shape[0])):
                    
                
                
                
                # eliminate the sensors that elicit a aximum below 0
                vals = max_idx[np.where(r2scores[max_idx] > 0)]
                
                    
                # choose the best alpha value
                # elbow method
                mscores = np.mean(scores, axis=-1)
                
                # get the highest TOLERANCE% of values
                cutoff_scores = np.percentile(scores, 100-quantile, axis=1, keepdims=True)
                scores_within_tolerance = np.where(mscores >= cutoff_scores)
                
               # max_scores = np.max(mscores, axis=1, keepdims=True)
                
                # within tolerance
                                
                # best lambdaindex per fold       
                # we favor simplicity; we choose the lowest lambda value that is
                # within 1% of the highest reconstruction accuracy values
                scores_peaks = [scores_within_tolerance[1][np.where(scores_within_tolerance[0] == fold_idx)][0] \
                                for fold_idx in list(range(mscores.shape[0]))]
                
                scores_alphaindex, scores_occurs = mode(scores_peaks)
                
                # now we repeat this for the MAE
                mmaes = np.mean(maes, axis=-1)
                
                cutoff_maes = np.percentile(mmaes, quantile, axis=1, keepdims=True)
                #min_maes = np.min(mmaes, axis=1, keepdims=True)
                
                maes_within_tolerance = np.where(mmaes <= cutoff_maes)
                
                maes_peaks = [maes_within_tolerance[1][np.where(maes_within_tolerance[0] == fold_idx)][0] \
                                for fold_idx in list(range(mmaes.shape[0]))]
                
                
                
                if occurs < 2:
                    logfile.write(f'Alphaindex {alphaindex} occurs only {occurs} times, taking median\n')
                    chosen_alphas = [alpha[peak] for peak in peaks]
                                        
                    # median, not mean
                    approximator = np.median(chosen_alphas)
                    
                    # find the nearest in the list of alphas
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                
                best_alpha = alpha[alphaindex]
                
                # visualize it                   
                fig,ax=plt.subplots(figsize=(5,4))
                ax.set_xscale('log')
                
                colors = sns.color_palette(palette='Set2', n_colors=mscores.shape[0])
                
                # legend
                legnames = []
                
                for i,fold in enumerate(list(range(mscores.shape[0]))):
                    ax.plot(alpha, mscores[i,:], color=colors[i])
                    ax.scatter(alpha[peaks[i]], mscores[i,peaks[i]], color='tomato', marker='*', zorder=2)
                    
                    legnames.append(str(i+1))
                    legnames.append(f'_{i+1}')
                                        
                ax.axvline(best_alpha, color='orange', ls='--', zorder=0)
                ax.set_ylabel('Reconstruction accuracy')
                ax.set_xlabel('Lambda value')
                ax.set_xmargin(0)
                ax.set_title(f'Best alpha: {np.round(alpha[alphaindex],2)}, idx {alphaindex}')
                plt.legend(legnames, title='fold', frameon=False) # [str(i) for i in list(range(mscores.shape[0]))])
                
                sns.despine()
                plt.tight_layout()
                
                
                
                
                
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