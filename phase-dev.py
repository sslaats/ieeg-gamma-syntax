# -*- coding: utf-8 -*-
"""
Created on Wed May 21 11:11:21 2025

@author: slaats
"""
import os
import numpy as np
import mne
from scipy.signal import hilbert
import pandas as pd
import pickle

# iMEEG / MRI / BIDS
import mne
import openneuro
from mne_bids import (
    BIDSPath,
    find_matching_paths,
    get_entity_vals,
    read_raw_bids,
)

from ieegTRFs.config import *

# %% BIDS settings
freq_dict = {'delta-phase': (0.5,4.0),
             'theta-phase': (4.0,8.0)}

subject = 'sub-05'
band = 'theta-phase'
lfreq,hfreq = freq_dict[band]

run = '1'

task = 'film' # not interested in resting state
suffix = 'ieeg' # only the ieeg data, not fmri
datatype = "ieeg"
extensions = [".eeg", ".vhdr", ".vmrk"]  # ignore .json files

# %%
scans = pd.read_csv(f'{DATA_PATH}/{subject}/ses-iemu/{subject}_ses-iemu_scans.tsv', sep='\t')

# % BIDS settings 
bids_path = BIDSPath(root=DATA_PATH, session='iemu', task=task, suffix=suffix,
                     acquisition='clinical', run=run,
                     datatype=datatype, extension=extensions[1])
bids_path = bids_path.update(subject=subject[-2:])

# get channels
channels_path = BIDSPath(subject=subject[-2:],
                            session='iemu',
                            suffix='channels',
                            extension='tsv',
                            datatype=datatype,
                            task=task,
                            acquisition='clinical',
                            root=DATA_PATH)
channels = pd.read_csv(str(channels_path.match()[0]), sep='\t', header=0, index_col=None)

# % load the data
raw = read_raw_bids(bids_path=bids_path, verbose=False)
raw.set_channel_types({ch_name: str(x).lower()
        if str(x).lower() in ['ecog', 'seeg', 'eeg'] else 'misc'
                        for ch_name, x in zip(raw.ch_names, channels['type'].values)})
raw.drop_channels([raw.ch_names[i] for i, j in enumerate(raw.get_channel_types()) if j == 'misc'])

# % pick ECoG channels
raw.pick(picks=['ecog'])

# drop bad channels
bad_channels = channels['name'][(channels['type'].isin(['ECOG', 'SEEG'])) & (channels['status'] == 'bad')].tolist()
raw.info['bads'].extend([ch for ch in bad_channels])
raw.drop_channels(raw.info['bads'])

# Load the data
raw.load_data()

# % Remove line frequency interference
raw.notch_filter(freqs=np.arange(50, 251, 50))

# rereference
raw, _ = mne.set_eeg_reference(raw.copy(), 'average')

# set_montage
# the coordinate frame of the montage
montage = raw.get_montage()
raw.set_montage(montage)

raw = raw.resample(sfreq=512)
    
# get events
events, event_id = mne.events_from_annotations(raw)

# get delta 
bandpassed = raw.copy().filter(lfreq, hfreq, fir_design='firwin')

# %%Hilbert transform
analytic_signal = hilbert(bandpassed._data, axis=1)
phase = np.angle(analytic_signal) # n_channels, n_times

# %% epochs of phase
info = raw.info.copy()
info['description'] = band

phase_raw = mne.io.RawArray(phase, info)

# %% epoch the raw
phase_epochs = mne.Epochs(phase_raw, events=events, tmin=0, tmax=31, preload=True, baseline=None)

# %%speech = 10003 (trigger)
speech_phase_epochs = phase_epochs[np.str_('10003')]
speech_phase_epochs = speech_phase_epochs.resample(sfreq=128)

# take a look at output
#speech_phase_epochs.plot()

# %% TRFs
import pandas as pd
from scipy.stats import mode

# local modules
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

# script settings
save = True
enable_plotting = True
overwrite = True

# Fit the TRFs
MODELS = []
RVALS = []

def complex_correlation(true_phase, y_pred_sin, y_pred_cos):
    """
    Computes the squared complex correlation (R²) between predicted and true phase
    across multiple sensors.
 
    Parameters:
    -----------
    true_phase : ndarray, shape (n_times, n_sensors)
        Ground truth phase (in radians) per sensor.
    y_pred_sin : ndarray, shape (n_times, n_sensors)
        Predicted sin(phase) per sensor.
    y_pred_cos : ndarray, shape (n_times, n_sensors)
        Predicted cos(phase) per sensor.
 
    Returns:
    --------
    r2_complex : ndarray, shape (n_sensors,)
        Complex R² values for each sensor (between 0 and 1).
    """
    # True unit vectors: shape (n_times, n_sensors)
    z_true = np.exp(1j * true_phase)
 
    # Predicted vectors: shape (n_times, n_sensors)
    z_pred = y_pred_cos + 1j * y_pred_sin
 
    # Elementwise complex dot product, mean over time
    r_complex = np.mean(np.conj(z_true) * z_pred, axis=0)
 
    # Return squared magnitude (R² analogue)
    return np.abs(r_complex) ** 2

# %%
model = 'main_distributional_topdown_bottomup'
features = FEATURES[model]

# %% change name for epochs
if band.split('-')[1] == 'phase':
    phase = True
else:
    phase = False

epochs = speech_phase_epochs.copy()
info = epochs.info

if phase:
    # take sin and cos of phase
    sin_phase = [np.sin(ep) for ep in speech_phase_epochs]
    cos_phase = [np.cos(ep) for ep in speech_phase_epochs]

# %% fit the TRFs
all_betas_sin = []
all_rvals_sin = []  
all_mae_sin = []

all_betas_cos = []
all_rvals_cos = []  
all_mae_cos = []

all_rvals = []

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=info['sfreq'])
                    
for i, (test_sin, test_cos) in enumerate(zip(sin_phase, cos_phase)):  
      
    # set up lists for training and testing data
    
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
    #logfile.write(f"Done with epoch {i}! Predicting...\n")
    
    yhat_sin = Xtest @ betas_sin # shape: len of (alphas, samples, channels)   
    yhat_cos = Xtest @ betas_cos
    
    # calculate complex correlation (to use for lambda parameter)
    ytest = np.squeeze(epochs[i]._data).T
    ytest = ytest[~nan_rows]
    
    rvals = [complex_correlation(ytest, yhat_sin[i,:,:], yhat_cos[i,:,:]) for i,_ in enumerate(alpha)]
    all_rvals.append(rvals)
    
# %% choose an alpha value
r2scores = np.array(all_rvals)

# use r2
# get the maximum for each channel and each fold
max_vals = np.max(r2scores, axis=1)
max_idx = np.argmax(r2scores, axis=1)

# remove all the sensors that never peak
max_vals = [max_vals[i,:][max_idx[i,:] != 0] for i in list(range(max_idx.shape[0]))]
max_idx = [max_idx[i,:][max_idx[i,:] != 0] for i in list(range(max_idx.shape[0]))]

# weight all the indices by their R2 value

# take the median of peaks in each fold
medians = [np.median(max_idx[i]) for i in list(range(len(max_idx)))]
modes = [mode(max_idx[i])[0] for i in list(range(len(max_idx)))]

alphaindex = int(np.round(np.median(medians)))    

best_alpha = alpha[alphaindex]
#logfile.write(f'Chosen alpha: {np.round(best_alpha, 4)}\n')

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

# %% now we extract the betas for the chosen alpha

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

# %% now we combine the coefficients of sin and cos
beta_magnitudes = np.sqrt(coef_sin**2 + coef_cos**2)
beta_angles = np.arctan2(coef_sin, coef_cos)

# turn into TRF model for saving
args = lags, info, features
TRF_magnitudes = TRF(beta_magnitudes, *args)
TRF_angles = TRF(beta_angles, *args)

# %% visualize everything
TRF_angles.plot_all()
TRF_magnitudes.plot_all()

# %% let's plot the output
fig,axes=plt.subplots(ncols=2, nrows=3)

for i,ft in enumerate(features):
    for type_index,betas in enumerate([beta_magnitudes, beta_angles]):       
        axes[i,type_index].plot(lags, betas[:,i,:])


# %%
                
scores_sin = np.asarray(all_rvals_sin)
maes_sin = np.asarray(all_mae_sin)

scores_cos = np.asarray(all_rvals_cos)
maes_cos = np.asarray(all_mae_cos)

# %% let's quickly do this separately
found_alphas = []

for maes in [maes_sin, maes_cos]:
    # choose the best alpha value
    # average mean absolute error over sensors
    mmaes = np.mean(maes, axis=-1)
    peaks = mmaes.argmin(1)

    prevpeaks = peaks.copy()

    # drop all occurrences of 49
    # this means there was no minimum in the distribution
    peaks = peaks[np.where(peaks != 49)]

    alphaindex, occurs = mode(peaks)

    if occurs < 3:
        chosen_alphas = [alpha[peak] for peak in peaks]
                            
        # median, not mean
        approximator = np.median(chosen_alphas)
        
        # find the nearest in the list of alphas
        alphaindex = (np.abs(alpha-approximator)).argmin()

    best_alpha = alpha[alphaindex]
    found_alphas.append(best_alpha)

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
        
# take the mean of the two
approximator = np.mean(found_alphas)

# find the nearest in the list of alphas
alphaindex = (np.abs(alpha-approximator)).argmin()
best_alpha = alpha[alphaindex]


# %%

# turn into TRF model for saving
args = lags, info, features
TRF_model_sin = TRF(coef_sin, *args)



        
# %% on the scores
found_alphas = []

for scores in [scores_sin, scores_cos]:
    # choose the best alpha value
    # average mean absolute error over sensors
    mscores = np.mean(scores, axis=-1)
    peaks = mscores.argmax(1)

    prevpeaks = peaks.copy()

    # drop all occurrences of 49
    # this means there was no minimum in the distribution
    peaks = peaks[np.where(peaks != 49)]

    alphaindex, occurs = mode(peaks)

    if occurs < 3:
        chosen_alphas = [alpha[peak] for peak in peaks]
                            
        # median, not mean
        approximator = np.median(chosen_alphas)
        
        # find the nearest in the list of alphas
        alphaindex = (np.abs(alpha-approximator)).argmin()

    best_alpha = alpha[alphaindex]
    found_alphas.append(best_alpha)

    if enable_plotting:
        
        # visualize it                   
        fig,ax=plt.subplots(figsize=(5,4))
        ax.set_xscale('log')
        
        colors = sns.color_palette(palette='Set2', n_colors=mmaes.shape[0])
        
        # legend
        legnames = []
        
        for i,fold in enumerate(list(range(mscores.shape[0]))):
            ax.plot(alpha, mscores[i,:], color=colors[i])
            
            if prevpeaks[i] in peaks:
                clr = 'blue'
            else:
                clr = 'cornflowerblue'
            
            ax.scatter(alpha[prevpeaks[i]], mscores[i,prevpeaks[i]], color=clr, marker='*', zorder=2)
            
            legnames.append(str(i+1))
            legnames.append(f'_{i+1}')
                                
        ax.axvline(best_alpha, color='grey', ls='--', alpha=0.7, zorder=0)
        ax.set_ylabel('R-value')
        ax.set_xlabel('Lambda value')
        ax.set_xmargin(0)
        ax.set_title(f'Best alpha: {np.round(alpha[alphaindex],2)}, idx {alphaindex}')
        plt.legend(legnames, title='fold', frameon=False)
        
        sns.despine()
        plt.tight_layout()

# take the mean of the two
approximator = np.mean(found_alphas)

# find the nearest in the list of alphas
alphaindex = (np.abs(alpha-approximator)).argmin()
        

# %%
    
# choose the best alpha value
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




