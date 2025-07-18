# -*- coding: utf-8 -*-
"""
Created on Mon May 26 16:52:20 2025

@author: slaats
"""
from ieegTRFs.config import *
from ieegTRFs.utils import lag_span, lag_matrix
from ieegTRFs.ieeg import TRF

import mne
import numpy as np
import pandas as pd
import pickle

# helper functions
def check_complex(amp, phase):
    """
    Author: Hugo Weissbart
    https://github.com/Hugo-W/feature-PAC/blob/main/notebooks/example_PAC_regressed.ipynb

    """
    if any(np.iscomplex(amp)):                                                                                                                              
        amp = abs(amp)                                                                                                                                      
    if any(np.iscomplex(phase)):                                                                                                                            
        phase = np.angle(phase)  
    return amp, phase


def modulation_index_canolty2006(amp, phase):
    """
    Author: Hugo Weissbart
    https://github.com/Hugo-W/feature-PAC/blob/main/notebooks/example_PAC_regressed.ipynb

    """
    # If complex input, take amplitude and phase angle manually first                                                                                       
    amp, phase = check_complex(amp, phase)
    return np.abs(np.mean(amp * np.exp(1j*phase)))

# %% settings
subject = 'sub-05'
band = 'delta-phase'

# directories
datadir = f'{DATA_PATH}/derivatives/preprocessed'
resultsdir = RES_PATH

# load the features - not z-scored
feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses.csv')

# trf settings
fit_intercept = True 
include_nan = False
alpha = np.logspace(-2,40, num=50, base=2)

# script settings
save = True

# %% load theta phase, gamma amplitude
with open(f'{datadir}/{subject}-{band}-epochs.pkl', 'rb') as f:
    phase_epochs = pickle.load(f)
    
with open(f'{datadir}/{subject}-gamma-epochs.pkl', 'rb') as f:
    amp_epochs = pickle.load(f)

# % TRF with crossvalidation
info = amp_epochs.info
lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=info['sfreq'])

# check if the epochs are 1 sample too long (gamma)
epoch_length = len(np.array(feature_df.loc[feature_df['epoch'] == 0]))

if amp_epochs[0]._data.shape[-1] > epoch_length:
    amp_epochs = amp_epochs.crop(tmin=0, tmax=epoch_length/info['sfreq'], include_tmax=False)
    
# since the epochs are spaced in time, 
# we apply baseline correction to gamma power
amp_epochs = amp_epochs.apply_baseline((None,None), verbose=False)

# %% get PAC for each epoch
PAC_epochs = []

for phase,amp in zip(phase_epochs, amp_epochs):
    fig,ax=plt.subplots()
    ax.plot(np.sin(phase[70,400:1000]))
    ax.plot(np.cos(phase[70,400:1000]))
    ax.plot(amp[70,400:1000])
    
    #%%
    pac = 
    
    
    for ix,chname in enumerate(info['ch_names']):
        pac = modulation_index_canolty2006(amp[ix,:], phase[ix,:])
        sensorpac.append(pac)
        
        test = np.expand_dims(amp[ix,:] * phase[ix,:], -1)

        
    PAC_epochs.append(np.vstack(sensorpac))
    


