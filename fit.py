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
band = 'hilbert-gamma'
sensitive_sensors = False
sensor_alpha = False
metric = 'MAE'
enable_plotting = True
split_epochs = False

# %% process and TRF
MODELS = []
RVALS = []

for subject in suitable['participant_id'].values:
        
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
    
    ##################################
    ##### sensitive sensor test  #####
    ##################################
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
        #plt.hist(wo_rvals)
        #TRF_model.plot_all()
        
        # remove not-working channels
        additional_bads = np.asarray(info.ch_names)[np.where(wo_rvals < 0)[0]]  
        print(f'Detected bad channels: {additional_bads}')
        print(f'{(len(additional_bads)/nchan)*100}% of chs were rejected')
        epochs.drop_channels(additional_bads)
        info = epochs.info
        
        
    ################################
    ##### loop over the models  ####
    ################################
    for model,features in reversed(FEATURES.items()):
        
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
                
                vals = feats[ft].values
                                
                tmp_ft = np.zeros((N))
                tmp_ft[word_onset_as_index] = vals
                
                # temporal smoother for regularization together with speech envelope
                tmp_ft = np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same')
                
                # now we scale just like the envelope
                tmp_ft = minmax_scale(tmp_ft) 
                
                lexical[ft].append(tmp_ft)
        
        #####################################################
        ##### if we want to split 12 times instead of 6  ####
        #####################################################
        if split_epochs:
            ## division of the epochs to use more data for training
            # and to correct for differences between epochs
                        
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
                    
            epochs = half_epochs.copy()
            lexical = half_lexical.copy()
            
        else:
            pass
                            
        ##########################################
        ##### run the TRF for all the alphas  ####
        ##########################################
        all_betas = []
        all_rvals = []  
        all_mse = []
        all_mae = []
                            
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
                
                # subtract mean only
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
                        
        scores = np.asarray(all_rvals)
     #   mses = np.asarray(all_mse)
     #   maes = np.asarray(all_mae)
            
        # choose the best alpha value
        # chosen method: for the largest model, choose the 50% best
        # performing electrodes across folds and lambda values
        if model == 'main_distributional_topdown_bottomup':
            
            # first we check if this has already been done
            if f'{subject}-lambdachannels.npy' not in os.listdir(f'{resultsdir}/{subject}'):
                # mean across folds and alphas to get an approximation of sensor quality
                sensor_means = np.mean(np.mean(scores, axis=0),axis=0)
                
                # we first pick the sensors that perform on average in 
                # the top 50%
                good_sensors = np.where(sensor_means > np.median(sensor_means))
                np.save(f'{resultsdir}/{subject}-lambdachannels.npy', good_sensors)
                
            else:
                good_sensors = np.load(f'{resultsdir}/{subject}-lambdachannels.npy')
                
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
                peaks[kf] = deriv.index(min(deriv)) - 1
                     
        #alphaindex = mode(peaks)[0]
        
        # instead of the mode, we take the mean
        chosen_alphas = [alpha[peak] for peak in peaks]
                            
        # weighted mean
        approximator = np.mean(chosen_alphas)
        
        # find the nearest in the list of alphas
        alphaindex = (np.abs(alpha-approximator)).argmin()
        best_alpha = alpha[alphaindex]
                
        # visualize it                   
        fig,ax=plt.subplots(figsize=(5,4))
        ax.set_xscale('log')
        colors = sns.color_palette(palette='crest', n_colors=sub_mscores.shape[-1])
        
        for i,fold in enumerate(list(range(sub_mscores.shape[-1]))):
            ax.plot(alpha,catch_r[i,:], color=colors[i])
            
            if i in adjusted_folds:
                k = 'orange'
            else:
                k = 'red'
            ax.scatter(alpha[peaks[i]], catch_r[i,peaks[i]], color=k, marker='*', zorder=2)
            
        ax.set_ylabel('R-value')
        ax.set_xlabel('Lambda value')
        ax.set_xmargin(0)
        ax.set_title(f'Result sensor weighting: {alphaindex}')
        
        sns.despine()
        plt.tight_layout()
        
        fig.savefig(f'{resultsdir}/{subject}/{subject}-{band}-{model}-alpha.svg')
        
        # now we get the scores and the TRF and store them
        # take the betas for the best alpha
        all_betas = np.asarray(all_betas)
        all_betas = all_betas[:,alphaindex,1:,:] # the 1: removes the intercept
        
        # get the mean over the stories for both betas and rvalues
        coef = np.mean(all_betas, axis=0).reshape(len(lags), len(features), -1)
        R_model = np.mean(scores[:,alphaindex,:], axis=0)
        
        # turn into TRF model for saving
        args = lags, info, features
        TRF_model = TRF(coef, *args)
            
        with open(f'{resultsdir}/{subject}/{subject}-{band}-{model}-TRF.pkl', 'wb') as f:
            pickle.dump(TRF_model, f)
            
        np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-R.npy', R_model)
        
      #  np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-scores.npy', scores)
       # np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-mses.npy', mses)
       # np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-maes.npy', maes)
       # np.save(f'{resultsdir}/{subject}/{subject}-{band}-{model}-coefs.npy', betasarray)
