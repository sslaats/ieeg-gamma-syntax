# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 14:43:57 2024

@author: slaats
"""
# %% load packages
import os
import numpy as np
import pandas as pd
import pickle
from scipy.stats import mode
import scipy
from sklearn.preprocessing import minmax_scale
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# iMEEG / MRI
import mne
from mne.datasets import fetch_fsaverage
from mne.viz import plot_alignment, snapshot_brain_montage
from mne.datasets import sample
from mne.time_frequency import EpochsTFR
import nibabel as nib

# local modules
from utils import lag_span, lag_matrix
from ieeg import TRF

# BIDS
import openneuro
from mne_bids import (
    BIDSPath,
    find_matching_paths,
    get_entity_vals,
    make_report,
    print_dir_tree,
    read_raw_bids,
    get_head_mri_trans,
    get_anat_landmarks
)

# %% feature dict
FEATURES = {"main_null":["envelope","onset","wf"],
            "main_surprisal":["envelope","onset","wf","surprisal"],
            "main_entropy":["envelope","onset","wf","entropy"],
            "main_distributional":["envelope","onset","wf","surprisal","entropy"],
            "main_topdown":["envelope","onset","wf","topdown"],
            "main_bottomup":["envelope","onset","wf","bottomup"],
            "main_leftcorner":["envelope","onset","wf","leftcorner"],
            "main_topdown_bottomup":["envelope","onset","wf","bottomup","topdown"],
            "main_topdown_leftcorner":["envelope","onset","wf","topdown","leftcorner"],
            "main_bottomup_leftcorner":["envelope","onset","wf","bottomup","leftcorner"],
            "main_syntax":["envelope","onset","wf","bottomup","topdown","leftcorner"],
            "main_surprisal_topdown":["envelope","onset","wf","surprisal","topdown"],
            "main_surprisal_bottomup":["envelope","onset","wf","surprisal","bottomup"],
            "main_surprisal_leftcorner":["envelope","onset","wf","surprisal","leftcorner"],
            "main_surprisal_topdown_bottomup":["envelope","onset","wf","surprisal","bottomup","topdown"],
            "main_surprisal_topdown_leftcorner":["envelope","onset","wf","surprisal","topdown","leftcorner"],
            "main_surprisal_bottomup_leftcorner":["envelope","onset","wf","surprisal","bottomup","leftcorner"],
            "main_surprisal_syntax":["envelope","onset","wf","surprisal","bottomup","topdown","leftcorner"],
            "main_entropy_topdown":["envelope","onset","wf","entropy","topdown"],
            "main_entropy_bottomup":["envelope","onset","wf","entropy","bottomup"],
            "main_entropy_leftcorner":["envelope","onset","wf","entropy","leftcorner"],
            "main_entropy_topdown_bottomup":["envelope","onset","wf","entropy","bottomup","topdown"],
            "main_entropy_topdown_leftcorner":["envelope","onset","wf","entropy","topdown","leftcorner"],
            "main_entropy_bottomup_leftcorner":["envelope","onset","wf","entropy","bottomup","leftcorner"],
            "main_entropy_syntax":["envelope","onset","wf","entropy","bottomup","topdown","leftcorner"],
            "main_distributional_topdown":["envelope","onset","wf","surprisal","entropy","topdown"],
            "main_distributional_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup"],
            "main_distributional_leftcorner":["envelope","onset","wf","surprisal","entropy","leftcorner"],
            "main_distributional_topdown_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup","topdown"],
            "main_distributional_topdown_leftcorner":["envelope","onset","wf","surprisal","entropy","topdown","leftcorner"],
            "main_distributional_bottomup_leftcorner":["envelope","onset","wf","surprisal","entropy","bottomup","leftcorner"],
            "main_distributional_syntax":["envelope","onset","wf","surprisal","entropy","bottomup","topdown","leftcorner"],
}

# %% suitable participants
participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')]

# %% download the data, bids settings
dataset = 'ds003688'
bids_root = 'C:/Users/slaats/Documents/data/ds003688'
savedir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/preprocessed'
# DO NOT UNCOMMENT unless you want to download the data:
#openneuro.download(dataset=dataset, target_dir=bids_root, include=os.listdir(bids_root)[1:]) 
#print_dir_tree(bids_root, max_depth=6)

task = 'film' # not interested in resting state
suffix = 'ieeg' # only the ieeg data, not fmri
sessions = get_entity_vals(bids_root, "session")
datatype = "ieeg"
extensions = [".eeg", ".vhdr", ".vmrk"]  # ignore .json files

bids_paths = find_matching_paths(bids_root, datatypes=datatype, 
                                 sessions=sessions, extensions=extensions)

# %% load the features
lexfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')

lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]

# %% trf settings
#model = 'main_distributional_topdown_bottomup'
#features = FEATURES[model]
fit_intercept = True #changed from True
include_nan = False
#info = raw.info
alpha = np.logspace(0,15, num=50, base=2) # 0, 15, 100, 2
band = 'hilbert-gamma'
sensitive_sensors = False
sensor_alpha = False
metric = 'MAE'
enable_plotting = True

# %% for debugging purposes
subject = 'sub-05'
model = 'main_null'
features = FEATURES[model]

with open(f'{savedir}/{subject}-{band}-epochs.pkl', 'rb') as f:
    epochs = pickle.load(f)
    
info = epochs.info
lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=epochs.info['sfreq'])

# %% process and TRF
MODELS = []
RVALS = []

for subject in suitable['participant_id'].values:
    
    try:
        with open(f'{savedir}/{subject}-{band}-epochs.pkl', 'rb') as f:
            epochs = pickle.load(f)
            
    except FileNotFoundError:
        continue
    
    # % TRF with crossvalidation
    info = epochs.info
    lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=epochs.info['sfreq'])
    
    if sensitive_sensors:
    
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
                y = minmax_scale(train_epoch).T #np.squeeze((train_epoch-np.mean(train_epoch,axis=1,keepdims=True))/np.std(train_epoch,axis=1,keepdims=True)).T
                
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
            print(f"Done with epoch {i}! Predicting...")
            
            yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
            scores = np.diag(np.corrcoef(yhat, ytest, rowvar=False), k=info['nchan'])
            
            wo_betas.append(betas)
            wo_rvals.append(scores)
            
        # average the betas and the scores across test epochs
        wo_betas = np.mean(np.asarray(wo_betas)[:, 1:, :], axis=0).reshape(len(lags), 1, nchan)
        wo_rvals = np.mean(np.asarray(wo_rvals), axis=0)
        
        # view the results
        args = lags, info, ['onset']
        TRF_model = TRF(wo_betas, *args)
        plt.hist(wo_rvals)
        TRF_model.plot_all()
        
        # remove not-working channels
        additional_bads = np.asarray(info.ch_names)[np.where(wo_rvals < 0)[0]]  
        print(f'Detected bad channels: {additional_bads}')
        print(f'{(len(additional_bads)/nchan)*100}% of chs were rejected')
        epochs.drop_channels(additional_bads)
        info = epochs.info
        
    for model,features in FEATURES.items():
        
        # %%
        # lexical predictors for the actual analysis
        lexical = {feat: [] for feat in features}
        
        for i,epoch in enumerate(epochs):
            feats = lexfeat.loc[lexfeat['epoch'] == i]
            N = epoch.data.shape[-1]
            nchan = epoch.data.shape[0]
            
            if 'envelope' in features:
                # read speech envelope
                # from file - for later
                env = np.load(f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/envelope-{i}.npy')
                
                if len(env) != N:
                    env = np.pad(env, (0,N-len(env)), 'constant')        
                    
                lexical['envelope'].append(env)
                
            # temporary zeros predictor
            tmp_wo = np.zeros((N))
            
            word_onset_as_index = np.array(np.round(feats['epochtime'].values * epochs.info['sfreq']), dtype=int)
            win = scipy.signal.windows.gaussian(epochs.info['sfreq'], std=0.015*epochs.info['sfreq'])
            
            if 'onset' in features:
                tmp_wo[word_onset_as_index] = 1
                lexical['onset'].append(np.apply_along_axis(np.convolve, 0, tmp_wo, win, 'same'))
            
            for ft in features:
                if ft in ['envelope', 'onset']:
                    continue
                
                # demean the values
                vals = feats[ft].values
                #vals = vals - np.mean(vals, keepdims=True)
                
                tmp_ft = np.zeros((N))
                tmp_ft[word_onset_as_index] = vals
                
                # temporal smoother
                # for regularization together with speech envelope
                
                tmp_ft = np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same')
                
                # now we scale just like the envelope
                tmp_ft = minmax_scale(tmp_ft) #tmp_ft - np.mean(/ np.std(tmp_ft, keepdims=True)
                
                #plt.plot(tmp_ft)
                lexical[ft].append(tmp_ft)
        
        ## division of the epochs to see if any better results can be found
        # half an epoch

        # %% divide all epochs in multiples
        if band == 'gamma':
            half_point = 1985
        else:
            half_point = 1984
        
        half_epochs = []
        
        half_lexical = {feat: [] for feat in features}
        
        for i, epoch in enumerate(list(epochs)):
            half_epochs.append(epoch[:,:1984])
            half_epochs.append(epoch[:,half_point:])
            
            for feat in half_lexical:
                half_lexical[feat].append(lexical[feat][i][:1984])
                half_lexical[feat].append(lexical[feat][i][half_point:])
                
        # %% test with the small epochs
        all_betas = []
        all_rvals = []  
        all_mse = []
        all_mae = []
        
        for i, test_epoch in enumerate(half_epochs):        
            # set up lists for training and testing data
            test = []
            x_train = []
            y_train = []
            
            # set up the covariance matrix
            XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
            Xty = np.zeros((len(lags)*len(features) + int(fit_intercept), epochs.info['nchan']))
            
            for j, train_epoch in enumerate(half_epochs):
                N = np.shape(train_epoch)[-1] # number of samples
                nchan = np.shape(train_epoch)[0] # number of channels
                
                # optional: apply temporal smoothing
                # optional: z-score / scale
                #y = np.squeeze((train_epoch-np.mean(train_epoch,axis=1,keepdims=True))/np.std(train_epoch,axis=1,keepdims=True)).T
                
                # subtract mean only
                y = np.squeeze(train_epoch-np.mean(train_epoch,axis=1,keepdims=True)).T
                
                # do nothing
                #y = train_epoch.T
                
                # min max scaling (between 0 and 1)
                y = minmax_scale(y) 
                
                # set up lag matrix
                epoch_ft = np.vstack([pred[j] for pred in half_lexical.values()]).T
                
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
            print(f"Done with epoch {i}! Predicting...")
            
            yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
            
            # calculate the reconstruction accuracy, 
            # MSE and MAE
            scores = np.asarray([np.diag(np.corrcoef(yhat[a, :, :], ytest, rowvar=False), k=info['nchan'])
                                 for a in range(len(alpha))])  # shape: alphas, channels
            mse = np.asarray([mean_squared_error(ytest, yhat[a,:,:], multioutput='raw_values') for a in range(len(alpha))]) # squared error
            mae = np.asarray([mean_absolute_error(ytest, yhat[a,:,:], multioutput='raw_values') for a in range(len(alpha))]) # absolute error
            
            all_betas.append(betas)
            all_rvals.append(scores)
            all_mse.append(mse)
            all_mae.append(mae)
            
        # combine the scores to pick the best alpha
        scores = np.asarray(all_rvals)
        mses = np.asarray(all_mse)
        maes = np.asarray(all_mae)
        
# %%
band = 'hilbert-gamma'
model = 'main_null'
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development'

sensor_alpha = True
fold_alpha = True
enable_plotting = False
metric = 'MAE'
alpha = np.logspace(0,15, num=100, base=2) # 0, 15, 100, 2

with open(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/alpha-{band}-{model}-log.txt', "w") as logfile:
    logfile.write(f'Alpha selection results for {band}\n')

    for subject in os.listdir(resultsdir):
        logfile.write(f'\n\n{subject}\n')
        
        # load the base model values & coefficients
        all_betas = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-coefs.npy')
        scores = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-scores.npy')
        mses = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mses.npy')
        maes = np.load(f'{resultsdir}/{subject}/{subject}-{band}-{model}-maes.npy')
        
        # sensor alpha
        if sensor_alpha:
            
            # we take the average over all folds
            mscores = scores.mean(axis=0)
            mmses = mses.mean(axis=0)
            mmaes = maes.mean(axis=0)
            
            # choose whether to use Mean Squared Error or
            # Mean Absolute Error for calculation
            if metric == 'MAE':
                mmet = mmaes.copy()
            elif metric == 'MSE':
                mmet = mmses.copy()
                
            # total score should be closest to 1 
            # namely: best model for score is close to 1
            # and best model for MAE or MSE is close to 0
            # we invert the model error metric to also be higher = better
            mmet_scaled = 1-minmax_scale(mmet, axis=0)
            scores_scaled = minmax_scale(mscores, axis=0)
            
            # now we want the total to be closest to 2
            
            # additionally, we want the difference to be also close to 1
            total_score = np.sum([mmet_scaled, scores_scaled],axis=0)
            total_difference = mmet_scaled - scores_scaled #np.subtract(mmet_scaled, scores_scaled)
            
            # we want the difference between the score and the difference
            # to be as large as possible - i.e., minimize the difference
            # and maximize the score
            decision_metric = np.subtract(total_score, total_difference)
            best_alpha = np.argmax(decision_metric, axis=0)
            
            logfile.write(f'Method used: decision metric (distance {metric} and scores\n')
            logfile.write(f'Sensor alpha indices are: {", ".join([str(a) for a in best_alpha])}\n')
            logfile.write(f'Sensor alpha values are: {", ".join([str(alpha[a]) for a in best_alpha])}\n')
            
            # visualize the choice
            if enable_plotting:
                
            #    fig,ax=plt.subplots()
             #   ax.set_xscale('log')
             #   colors=sns.color_palette('crest', n_colors=len(info.ch_names))
                
              #  for i,chname in enumerate(info.ch_names):
               #     ax.plot(alpha,mscores[:,i], color=colors[i])
               
    
                for i,chname in enumerate(list(range(total_score.shape[-1]))):
                
                    fig,ax=plt.subplots()
                    ax.set_xscale('log')
                    ax.plot(alpha, total_score[:,i])
                    ax.plot(alpha, total_difference[:,i])
                    ax.plot(alpha, decision_metric[:,i])
                    ax.scatter(alpha[best_alpha[i]], decision_metric[best_alpha[i],i], \
                               marker='*', color='red',zorder=3)
                    ax.legend(['sum', 'difference', 'decision'])
                    ax.set_title(chname)
                
            # % visualize
            # the peaks for alpha
            if enable_plotting:
                for i in list(range(10)): #list(range(scores.shape[-1])):
                    fig,ax=plt.subplots(ncols=2,figsize=(6,4))
                    #ax.set_ylim(-0.15, 0.2)
                    rmean = np.mean(scores[:,:,i],axis=0)
                    rstd = np.std(scores[:,:,i],axis=0)
                    #ax.set_ylim(-0.25, 0.25)
                    ax[0].plot(alpha, rmean.T)
                    ax[0].fill_between(x=alpha, y1=(rmean-rstd).T, y2=(rmean+rstd).T, alpha=0.5)
                    ax[0].set_xscale('log')
                    ax[0].set_xlabel('lambda value')
                    ax[0].set_ylabel('R-value')
                    
                    # show the highest value of R
                    hval = max(rmean)
                    ihval = np.where(rmean == hval)
                    
                    ax[0].scatter(alpha[ihval],hval, marker="*", color='red', zorder=3)
                    ax[0].set_title(f'Best alpha: {np.round(alpha[ihval][0])}')
                    
                   # mmean = np.mean(mses[:,:,i],axis=0)
                    #mstd = np.std(mses[:,:,i],axis=0)
                    
                    mamean = np.mean(maes[:,:,i],axis=0)
                    mastd = np.std(maes[:,:,i],axis=0)                    
                    
                    ax[1].set_xscale('log')
                    ax[1].set_xlabel('lambda value')
                    ax[1].set_ylabel('Mean squared/absolute error')
                               
                    ax[1].plot(alpha, mamean.T)
                   # ax[1].fill_between(x=alpha, y1=(mamean-mastd).T, y2=(mamean+mastd).T, alpha=0.5)
                    
                    # show the lowest value of MSE
                    laval = min(mamean)
                    ilaval = np.where(mamean == laval)
                    ax[1].scatter(alpha[ilaval],laval, marker="*", color='red', zorder=3)
                    
                    ax[1].set_title(f'Best alpha: {np.round(alpha[ilaval][0])}')
                     
                
                    plt.suptitle(info.ch_names[i])
                    plt.tight_layout()
                    
                    sns.despine()
                    
                if sensor_alpha:
                    # something is wrong but I don't know what
                    # I think it is the difference in alpha values
                    # must normalize the beta for alpha
                    
                   
                    
                    # we get the betas
                    all_betas_array = np.asarray(all_betas)
                    
                    # mean over epochs
                    #all_betas_mean = np.mean(all_betas_array,axis=0)
                    
                    # select the selected alpha values
                    all_betas_sel = np.asarray([all_betas_array[:,a,1:,i] for i,a in enumerate(best_alpha)]) # the 1: removes the intercept
                          
                    # reshape
                    coef = np.mean(all_betas_sel, axis=1).reshape(len(lags), len(features), -1)
                    
                    # we do the same for the scores
                    scores_mean = np.mean(scores, axis=0)
                    R_model = np.asarray([scores_mean[a,i] for i,a in enumerate(best_alpha)])   
                      
        del mscores, mmses, mmaes
        
        if fold_alpha:
            
            logfile.write('Fold alpha values\n')
            # we take the average over sensors
            mscores = scores.mean(axis=-1).T
            mmses = mses.mean(axis=-1).T
            mmaes = maes.mean(axis=-1).T
            
            for alphamethod in ['difference', 'weighted', 'R2', 'R2-mean', 'MAE', 
                                'MAE-mean',
                                'derivative', 'sensor_weighting']:
           
                logfile.write(f'Method used: {alphamethod}\n')
                
                if alphamethod == 'difference':
                    
                    # choose whether to use Mean Squared Error or
                    # Mean Absolute Error for calculation
                    if metric == 'MAE':
                        mmet = mmaes.copy()
                    elif metric == 'MSE':
                        mmet = mmses.copy()
                        
                    minima = np.argmin(mmet,axis=0)   
                    maxima = np.argmax(mscores,axis=0)
                    
                    # total score should be closest to 1 
                    # namely: best model for score is close to 1
                    # and best model for MAE or MSE is close to 0
                    # we invert the model error metric to also be higher = better
                    mmet_scaled = 1- minmax_scale(mmet, axis=0)
                    scores_scaled = minmax_scale(mscores, axis=0)
                    
                    # now we want the total to be closest to 2
                    
                    # additionally, we want the difference to be also close to 1
                    total_score = np.sum([mmet_scaled, scores_scaled],axis=0)
                    total_difference = mmet_scaled - scores_scaled #np.subtract(mmet_scaled, scores_scaled)
                    
                    # we want the difference between the score and the difference
                    # to be as large as possible - i.e., minimize the difference
                    # and maximize the score
                    decision_metric = np.subtract(total_score, total_difference)
                    best_alpha = mode(np.argmax(decision_metric, axis=0))[0]
                    
                    logfile.write(f'Best alpha index: {best_alpha}; value: {alpha[best_alpha]}\n')
                    
                    if enable_plotting:
                        
                        figi,axi = plt.subplots(ncols=2,figsize=(6,3))
                        
                        cmap = sns.color_palette(palette='Spectral',n_colors=mscores.shape[-1])
                        for i,fold in enumerate(list(range(mscores.shape[-1]))):
                            axi[0].set_xscale('log')
                            axi[0].plot(alpha, mscores[:,i],color=cmap[i])
                            axi[0].scatter(alpha[maxima[i]],
                                           mscores[maxima[i],i],
                                         #  np.asarray(
                               # [mscores[i,a] for a,i in enumerate(maxima)]), 
                                marker='*', color='r',zorder=2)
                            
                            axi[1].set_xscale('log')
                            axi[1].plot(alpha, mmet[:,i],color=cmap[i])
                            axi[1].scatter(alpha[minima[i]],
                                           mmet[minima[i],i],
                                           #np.asarray(
                            #    [mmet[i,a] for a,i in enumerate(minima)]), 
                                marker='*', color='r',zorder=2)
                        
                        actual_labels = [str(i) for i in list(range(mscores.shape[-1]))]
                        hidden_labels = [''.join(['_',str(i)]) for i in list(range(mscores.shape[-1]))]
                        labels = []
                        
                        for x,y in zip(actual_labels,hidden_labels):
                            labels.append(x)
                            labels.append(y)
                        
                        axi[1].legend(labels, title='Fold', 
                                      frameon=False, bbox_to_anchor=[1.5,1.2])
                        
                        axi[0].set_title('R2 values')
                        axi[1].set_title(metric)
                                        
                        sns.despine()
                        plt.tight_layout()
    
                                
                elif alphamethod == 'weighted':
                    
                    # we get the highest R-values
                    peaks = mscores.argmax(0)
                    
                    # catch function: if reconstruction accuracy never peaks, take value
                    # BEFORE reconstruction accuracy takes a steep dive.
                    catch_r = scores.mean(-1)
                    
                    adjusted_folds = []
                    for kf in list(range(mscores.shape[-1])):
                        if all([catch_r[kf,i+1] < catch_r[kf,i] for i in list(range(len(alpha)-1))]):
                            print(f'R-value only decreases in fold {kf}')                
                            adjusted_folds.append(kf)
                            deriv = [catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))]
                            peaks[kf] = deriv.index(min(deriv)) - 1
                                                
                    # we take the weighted mean - weighted on the basis of the obtained R-value
                    r = [mscores[peaks[i],i] for i in list(range(mscores.shape[-1]))]
                    rscale = minmax_scale(r) # the lowest receives weight 0, highest receives weight 1
                    chosen_alphas = [alpha[peak] for peak in peaks]
                    
                    # weighted mean
                    weighted_alphas = [(rs * ca)/sum(rscale) for rs,ca in zip(rscale, chosen_alphas)]
                    approximator = sum(weighted_alphas)
                    
                    # find the nearest in the list of alphas
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                    best_alpha = alpha[alphaindex]
                    
                    logfile.write(f'Best alpha index: {alphaindex}; value: {best_alpha}\n')
                    
                elif alphamethod == 'R2':
                    # obtain the highest alpha value
                    peaks = mscores.argmax(0)
                    alphaindex = mode(peaks)[0]
                                        
                    logfile.write(f'Best alpha index: {alphaindex}; value: {alpha[alphaindex]}, occurrences: {mode(peaks)[1]}\n')
                    
                elif alphamethod == 'MAE':
                    peaks = mmaes.argmin(0)
                    alphaindex = mode(peaks)[0]
                    
                    logfile.write(f'Best alpha index: {alphaindex}; value: {alpha[alphaindex]}, occurrences: {mode(peaks)[1]}\n')
                    
                elif alphamethod == 'MAE-mean':
                    
                    peaks = mmaes.argmin(0)
                    chosen_alpha = [alpha[peak] for peak in peaks]
                    approximator = np.mean(chosen_alpha)
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                    best_alpha = alpha[alphaindex]
                        
                    logfile.write(f'Best alpha index: {alphaindex}; value: {alpha[alphaindex]}, occurrences: {mode(peaks)[1]}\n')
                    
                    
                elif alphamethod == 'R2-mean':
                    
                    peaks = mscores.argmax(0)
                    best_alpha = mode(peaks)[0]
                    
                    approximator = np.mean(alpha[best_alpha]) # mean instead of mode?
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                    best_alpha = alpha[alphaindex]
                    
                    logfile.write(f'Best alpha index: {alphaindex}; value: {best_alpha}\n')
                    
                elif alphamethod == 'derivative':
                    # obtain the highest alpha value
                    peaks = mscores.argmax(0)                
                
                    # catch function: if reconstruction accuracy never peaks, take value
                    # BEFORE reconstruction accuracy takes a steep dive.
                    catch_r = scores.mean(-1)
                    
                    adjusted_folds = []
                    for kf in list(range(mscores.shape[-1])):
                        if all([catch_r[kf,i+1] < catch_r[kf,i] for i in list(range(len(alpha)-1))]):
                            print(f'R-value only decreases in fold {kf}')                
                            adjusted_folds.append(kf)
                            deriv = [catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))]
                            peaks[kf] = deriv.index(min(deriv)) - 5
                                 
                    alphaindex = mode(peaks)[0]
                                        
                    logfile.write(f'Best alpha index: {alphaindex}; value: {alpha[alphaindex]}\n')
                   
                    fig,ax=plt.subplots(figsize=(6,4))
                    ax.set_xscale('log')
                    colors = sns.color_palette(palette='crest', n_colors=mscores.shape[-1])
                    
                    for i,fold in enumerate(list(range(mscores.shape[-1]))):
                        ax.plot(alpha,catch_r[i,:], color=colors[i])
                        
                        if i in adjusted_folds:
                            k = 'orange'
                        else:
                            k = 'red'
                        ax.scatter(alpha[peaks[i]], catch_r[i,peaks[i]], color=k, marker='*',zorder=2)
                        
                elif alphamethod == 'sensor_weighting':
                    # mean across folds and alphas to get an approximation of sensor quality
                    sensor_means = np.mean(np.mean(scores, axis=0),axis=0)
                    
                    # we first pick the sensors that perform on average in 
                    # the top 50%
                    good_sensors = np.where(sensor_means > np.median(sensor_means))
                    sub_scores = scores[:,:,good_sensors]
                        
                    # then we use the normal with derivative adjustment if necessary
                    sub_mscores = np.squeeze(np.mean(sub_scores,axis=-1)).T
                    
                    # obtain the highest alpha value
                    peaks = sub_mscores.argmax(0)                
                
                    # catch function: if reconstruction accuracy never peaks, take value
                    # BEFORE reconstruction accuracy takes a steep dive.
                    catch_r = sub_mscores.copy().T
                    
                    adjusted_folds = []
                    for kf in list(range(sub_mscores.shape[-1])):
                        if all([catch_r[kf,i+1] < catch_r[kf,i] for i in list(range(len(alpha)-1))]):
                            print(f'R-value only decreases in fold {kf}')                
                            adjusted_folds.append(kf)
                            deriv = [catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))]
                            peaks[kf] = deriv.index(min(deriv)) - 5
                                 
                    #alphaindex = mode(peaks)[0]
                    
                    # instead of the mode, we take the mean
                    chosen_alphas = [alpha[peak] for peak in peaks]
                                        
                    # weighted mean
                    approximator = np.mean(chosen_alphas)
                    
                    # find the nearest in the list of alphas
                    alphaindex = (np.abs(alpha-approximator)).argmin()
                    best_alpha = alpha[alphaindex]
                                      
                    fig,ax=plt.subplots(figsize=(6,4))
                    ax.set_xscale('log')
                    colors = sns.color_palette(palette='crest', n_colors=sub_mscores.shape[-1])
                    
                    for i,fold in enumerate(list(range(sub_mscores.shape[-1]))):
                        ax.plot(alpha,catch_r[i,:], color=colors[i])
                        
                        if i in adjusted_folds:
                            k = 'orange'
                        else:
                            k = 'red'
                        ax.scatter(alpha[peaks[i]], catch_r[i,peaks[i]], color=k, marker='*',zorder=2)
                        
                    ax.set_title(f'Result sensor weighting: {alphaindex}')
                    logfile.write(f'Best alpha index: {alphaindex}; value: {alpha[alphaindex]}; number: {mode(peaks)[1]}\n')
                        
                    
                    # %%
                    
                """
                tmpfig,tmpax=plt.subplots()
            
                before_peaks = []
                for kf in list(range(mscores.shape[-1])):
                    deriv = list(abs(np.asarray([catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))])))
                    tmpax.plot(deriv)
                    
                    tmpax.scatter(deriv.index(max(deriv))-1, deriv[deriv.index(max(deriv))-1], color='red', marker='*', zorder=2)
                    before_peaks.append(deriv.index(max(deriv))-1)
                    
                alphaindex = mode(before_peaks)[0]
                best_alpha = alpha[alphaindex]
                    
                
                for kf in list(range(mscores.shape[-1])):
                    if all([catch_r[kf,i+1] < catch_r[kf,i] for i in list(range(len(alpha)-1))]):
                        print(f'R-value only decreases in fold {kf}')                        
                        deriv = [catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))]
                        deriv_deriv = list(abs(np.array([deriv[i+1] - deriv[i] for i in list(range(len(alpha)-2))])))
                        peaks[kf] = deriv_deriv.index(min(deriv_deriv)) - 1
                            
                fig,ax=plt.subplots(figsize=(6,4))
                ax.set_xscale('log')
                colors = sns.color_palette(palette='crest', n_colors=mscores.shape[-1])
                
                for i,fold in enumerate(list(range(mscores.shape[-1]))):
                    ax.plot(alpha,catch_r[i,:], color=colors[i])
                    ax.scatter(alpha[peaks[i]], catch_r[i,peaks[i]], color='red', marker='*',zorder=2)
                
                alphaindex = mode(peaks)[0]
                best_alpha = alpha[alphaindex]     
                
            fig,ax=plt.subplots()
            for kf in list(range(mscores.shape[-1])):
                deriv = [catch_r[kf,i+1] - catch_r[kf,i] for i in list(range(len(alpha)-1))]
                deriv_deriv = [deriv[i+1] - deriv[i] for i in list(range(len(deriv)-1))]
                #ax.plot(deriv)
                ax.plot(abs(np.asarray(deriv_deriv)))
                """
                
                
                """
                if enable_plotting:
                    
                    fig,ax=plt.subplots(figsize=(6,4))
                    ax.set_xscale('log')
                    colors = sns.color_palette(palette='crest', n_colors=mscores.shape[-1])
                    
                    for i,fold in enumerate(list(range(mscores.shape[-1]))):
                        ax.plot(alpha,catch_r[i,:], color=colors[i])
                        ax.scatter(alpha[before_peaks[i]], catch_r[i,before_peaks[i]], color='red', marker='*',zorder=2)
            
            
            #%%
            
            
    
                
                # %%
              #  axi[1].scatter(alpha[minima[i]],mmet[minima[i],i], marker='*', color='r',zorder=2)
                                
                
                for i,fold in enumerate(list(range(12))):
                    
                    
                    fig,ax=plt.subplots()
                    ax.set_xscale('log')
                    ax.plot(alpha, total_score[:,i])
                    ax.plot(alpha, total_difference[:,i])
                    ax.plot(alpha, decision_metric[:,i])
                    ax.scatter(alpha[best_alpha[i]], decision_metric[best_alpha[i],i], \
                               marker='*', color='red',zorder=3)
                    ax.legend(['sum', 'difference', 'decision'])
                    ax.set_title(fold)
                    
                    #%%
            approximator = np.mean(alpha[best_alpha]) # mean instead of mode?
            alphaindex = (np.abs(alpha-approximator)).argmin()
            best_alpha = alpha[alphaindex]
            
            # take the betas for the best alpha
            all_betas = np.asarray(all_betas)
            all_betas = all_betas[:,alphaindex,1:,:] # the 1: removes the intercept
            
            # get the mean over the stories for both betas and rvalues
            coef = np.mean(all_betas, axis=0).reshape(len(lags), len(features), -1)
            R_model = np.mean(scores[:,alphaindex,:], axis=0)
        
#%%
            
            # turn into TRF model for saving
            args = lags, info, features
            TRF_model = TRF(coef, *args)
            
            # visualize    
            TRF_model.plot_all()
            
            fig,ax=plt.subplots()
            ax.hist(R_model)
          
            # %%
            with open(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-TRF-{band}-{model}.pkl', 'wb') as f:
                pickle.dump(TRF_model, f)
                
            with open(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-R-{band}-{model}.pkl', 'wb') as f:
                pickle.dump(R_model, f)
                
            MODELS.append(coef)
            RVALS.append(R_model)
            print('\n')

         
        #%% normal 
        for i, test_epoch in enumerate(list(epochs)):        
            # set up lists for training and testing data
            test = []
            x_train = []
            y_train = []
            
            # set up the covariance matrix
            XtX = np.zeros((len(lags)*len(features) + int(fit_intercept), len(lags)*len(features) + int(fit_intercept)))
            Xty = np.zeros((len(lags)*len(features) + int(fit_intercept), epochs.info['nchan']))
            
            for j, train_epoch in enumerate(list(epochs)):
                N = np.shape(train_epoch)[-1] # number of samples
                nchan = np.shape(train_epoch)[0] # number of channels
                
                # optional: apply temporal smoothing
                # do nothing
                #y = train_epoch.T
                
                # optional: z-score / scale 
                                #y = np.squeeze((train_epoch-np.mean(train_epoch,axis=1,keepdims=True))/np.std(train_epoch,axis=1,keepdims=True)).T
                
                # subtract mean
                y = np.squeeze(train_epoch-np.mean(train_epoch,axis=1,keepdims=True)).T
                
                # min max scaling (between 0 and 1)
                y = minmax_scale(y)
                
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
            u, s, v = np.linalg.svd(XtX) 
            betas = [(u @ np.diag(1/(s+a))) @ v @ Xty for a in alpha] 
            
            print(f"Done with epoch {i}! Predicting...")
            
            yhat = Xtest @ betas # shape: len of (alphas, samples, channels)     
            scores = np.asarray([np.diag(np.corrcoef(yhat[a, :, :], ytest, rowvar=False), k=info['nchan'])
                                 for a in range(len(alpha))])  # shape: alphas, channels
            
            #fig,ax=plt.subplots()
            #ax.plot(alpha, scores)
            #ax.set_xscale('log')
            #ax.set_title(f'{subject} - test-epoch nr. {i}')
            
            all_betas.append(betas)
            all_rvals.append(scores)
            
        scores = np.asarray(all_rvals)
        
        if sensor_alpha:
            
           # average over folds
           
            
           # print(scores)
           peaks = scores.argmax(1)
           best_alpha = mode(peaks)
            
            
            # catch function: if reconstruction accuracy never peaks, take value
            # BEFORE reconstruction accuracy takes a steep dive.
            #for kfold in list(range(len(epochs))):
             #   for sensor in list(range(scores.shape[-1])):
              #      catch_r = scores[:,:,sensor]
               #     if all([catch_r[kfold,i+1] < catch_r[kfold,i] for i in list(range(len(alpha)-1))]):
                #        deriv = [catch_r[kfold,i+1] - catch_r[kfold,i] for i in list(range(len(alpha)-1))]
                 #       peaks[kfold,sensor] = deriv.index(min(deriv))
            
            # get the peak in alpha for every sensor
                        
            # % get the highest alpha
            
            # % visualize
            # the peaks for alpha
            for i in list(range(scores.shape[-1])):
                fig,ax=plt.subplots()
                ax.set_ylim(-0.25, 0.25)
                ax.plot(alpha, scores[:,:,i].T)
                ax.set_xscale('log')
                ax.set_xlabel('lambda value')
                ax.set_ylabel('R-value')
                ax.set_title(info.ch_names[i])
                ax.legend(['Epoch 0','Epoch 1','Epoch 2','Epoch 3','Epoch 4', 'Epoch 5'],
                          loc='lower right', frameon=False)
                #ax.set_title(f'Best lambda: {best_alpha}')
            #fig.savefig(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-{band}-{model}-sensorwise-alpha.svg')
            
            
            
            
        else:

            peaks = scores.mean(-1).argmax(1)  # Take the mean over sensors & maximum value over alphas
            
            # catch function: if reconstruction accuracy never peaks, take value
            # BEFORE reconstruction accuracy takes a steep dive.
            catch_r = scores.mean(-1)
        
            for kfold in list(range(len(epochs))):
                if all([catch_r[kfold,i+1] < catch_r[kfold,i] for i in list(range(len(alpha)-1))]):
                    deriv = [catch_r[kfold,i+1] - catch_r[kfold,i] for i in list(range(len(alpha)-1))]
                    peaks[kfold] = deriv.index(min(deriv))
                
            #alphaindex,_ = mode(peaks)
            alphaindex = int(np.mean(peaks))
            best_alpha = alpha[alphaindex]
            
            # take the betas for the best alpha
            all_betas = np.asarray(all_betas)
            all_betas = all_betas[:,alphaindex,1:,:] # the 1: removes the intercept
            
            # get the mean over the stories for both betas and rvalues
            coef = np.mean(all_betas, axis=0).reshape(len(lags), len(features), -1)
            R_model = np.mean(scores[:,alphaindex,:], axis=0)
            
            # turn into TRF model for saving
            args = lags, info, features
            TRF_model = TRF(coef, *args)
            
            # % visualize
            # the peaks for alpha
            fig,ax=plt.subplots()
            ax.plot(alpha, catch_r.T)
            ax.set_xscale('log')
            ax.set_xlabel('lambda value')
            ax.set_ylabel('R-value')
            ax.legend(['Epoch 0','Epoch 1','Epoch 2','Epoch 3','Epoch 4', 'Epoch 5'],
                      loc='lower right', frameon=False)
            ax.set_title(f'Best lambda: {best_alpha}')
            fig.savefig(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-{band}-{model}-alpha.svg')
            
            TRF_model.plot_all()
            
            fig,ax=plt.subplots()
            ax.hist(R_model)
            
            with open(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-TRF-{band}-{model}.pkl', 'wb') as f:
                pickle.dump(TRF_model, f)
                
            with open(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/{subject}-R-{band}-{model}.pkl', 'wb') as f:
                pickle.dump(R_model, f)
                
            MODELS.append(coef)
            RVALS.append(R_model)
            print('\n')

# %% plot this
for m,r in zip(MODELS, RVALS):
    print(r.shape)
    fig,ax=plt.subplots(ncols=2, figsize=(10,4))
    ax[0].plot(np.squeeze(m))
    ax[1].hist(r)
    
# %% get the 10% best sensors per participant & average
from heapq import nlargest

for fix in range(len(features)):
    fig,ax=plt.subplots()
    ix_means = []
    for coef,rval in zip(MODELS, RVALS):
        largest = nlargest(int(len(rval)/10), rval)
        large_ix = np.where(rval >= min(largest))

        mean_coef = np.mean(coef[:,fix,large_ix],axis=-1)[3:-3,:]
        std = np.std(coef[:,fix,large_ix],axis=-1)[3:-3,:]
        ax.plot(lags[3:-3]/info['sfreq'], mean_coef)
        ax.fill_between(lags[3:-3]/info['sfreq'], y1=np.squeeze(mean_coef-std), y2=np.squeeze(mean_coef+std), alpha=0.5)
        ax.set_title(features[fix])
        ix_means.append(mean_coef)
        
    
    fig,ax=plt.subplots()
    
    mmean = np.squeeze(np.mean(ix_means, axis=0))
    ax.plot(lags[3:-3]/info['sfreq'], mmean)
    mstd = np.squeeze(np.std(ix_means, axis=0))
    ax.fill_between(lags[3:-3]/info['sfreq'], y1=np.squeeze(mmean-mstd), y2=np.squeeze(mmean+mstd), alpha=0.5)
    ax.set_title(f'Average of {features[fix]}')    


# %%
"""

# anatomical MRI
t1_fname = f'{bids_root}/{subject}/ses-mri3t/anat/{subject}_ses-mri3t_run-1_T1w.nii.gz'

# extract nii.gz
img = nib.load(t1_fname)

# %%
from nilearn.plotting import plot_anat
import matplotlib.pyplot as plt

# channel locations
ch_locs=np.asarray([ch['loc'][:3] for ch in raw.info['chs']])

# Plot it
fig, axs = plt.subplots(len(raw.ch_names), 1, figsize=(7, 7), facecolor="k")
for point_idx, label in enumerate(raw.ch_names):
    plot_anat(
        t1_fname,
        axes=axs[point_idx],
        cut_coords=ch_locs[point_idx, :],
        title=label,
        vmax=120,
    )

plot_anat(t1_fname, cut_coords=ch_locs, title='all sensors', annotate=True)

# %%
fig = plot_alignment(
    raw.info,
    trans="fsaverage",
    subject="fsaverage",
    subjects_dir=bids_root,
    surfaces=["pial"],
    coord_frame="head",
    sensor_colors=(1.0, 1.0, 1.0, 0.5),
)
mne.viz.set_3d_view(fig, azimuth=0, elevation=70, focalpoint="auto", distance="auto")

xy, im = snapshot_brain_montage(fig, raw.info)

# %%
mne.gui.locate_ieeg(raw.info, subj_trans, CT_aligned,
                    subject='sample_seeg',
                    subjects_dir=misc_path / 'seeg')
"""