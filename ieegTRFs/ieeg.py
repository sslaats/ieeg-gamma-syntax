# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 13:49:35 2024

@author: slaats
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from statistics import mode
from sklearn.model_selection import KFold
import mne

class TRF(object):
    """
    A quick wrapper class to use TRF as Evoked mne data
    
    Author: Hugo Weissbart    
    """
    def __init__(self, beta, lags, info, features=["Envelope"], intercept=None):
        self.coef_ = beta
        self.intercept_ = intercept
        self.info = info
        self.lags = lags
        self.times = lags/info['sfreq']
        self.trf = {}
        self.feat_names = features
        for k, f in enumerate(features):
            self.trf[f] = mne.EvokedArray(beta[:, k, :].T, info, tmin=lags[0]/info['sfreq'])
        self.nfeats = len(features)
        
    def __getitem__(self, f):
        return self.trf[f]
    
    def plot_single(self, f, *args, **kwargs):
        self.trf[f].plot(*args, **kwargs)
        
    def plot_all(self, spatial_colors=True, sharey=True, **kwargs):
        f, ax = plt.subplots(1, self.nfeats, figsize=(6*self.nfeats, 4), squeeze=False, sharey=sharey)
        for k, aax in enumerate(ax[0, :]):
            #aax.plot(self.times, self.coef_[:, k, :], 'k', alpha=0.3)
            self.trf[self.feat_names[k]].plot(axes=aax, spatial_colors=spatial_colors, **kwargs, show=False)
            aax.set_title(self.feat_names[k])
        if spatial_colors:
            while len(f.get_axes()) > self.nfeats + 1: # remove all but one color legend
                f.get_axes()[self.nfeats].remove()
        return f
            
    def plot_joint_single(self, f, *args, **kwargs):
        self.trf[f].plot_joint(*args, **kwargs)

def epoch_variable(raw, events=None, prestim=0, poststim=0):
    """
    Epochs mne.Raw into variable duration epochs on the basis of
    the event information in the raw data.
    
    input
    -----
    raw :   mne.Raw object
    prestim : float | time in seconds before stimulus starts
    poststim : float | time in seconds after stimulus has ended
    
    output
    -----
    epochs : list of mne.EpochsArray | the epochs
    onsets : np.array | onset times
    offsets : np.array | offset times
    """
    if events==None:
        print('\nReading events...')
        events = mne.find_events(raw)
    
    onsets = events[::2]
    offsets = events[1::2]
        
    epochs = []
    for onset, offset in zip(onsets, offsets):
        t_idx = raw.time_as_index([onset[0]/raw.info['sfreq']-prestim, offset[0]/raw.info['sfreq']+poststim])
        epoch, times = raw[:, t_idx[0]:t_idx[1]]
        epochs.append(mne.EpochsArray(np.expand_dims(epoch, 0), raw.info, tmin=-prestim, verbose=False))
        
    print('Epoching done: {0} trials found.'.format(len(epochs)))
    
    return epochs, onsets[:np.shape(offsets)[0],2], offsets[:,2]

def see_label(label, atlas='HCPMMP1', 
                 subjects_dir='C:/Users/slaats/Documents/data/ds003688/derivatives/freesurfer/subjects'):
    labels = mne.read_labels_from_annot(
        "fsaverage", atlas, "lh", subjects_dir=subjects_dir
    )
    
    brain = mne.viz.Brain(
        "fsaverage",
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex="low_contrast",
        background="white",
        size=(800, 600),
    )
    brain.add_annotation(atlas)
    
    if type(label) == str:
        aud_label = [l for l in labels if l.name == label][0]
        brain.add_label(aud_label, borders=False)
        
    elif type(label) == list:
        for lab in label:      
            aud_label = [l for l in labels if l.name == lab][0]
            brain.add_label(aud_label, borders=False)