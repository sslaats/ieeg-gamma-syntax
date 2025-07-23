# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 13:49:35 2024

@author: slaats
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import mne
import pickle 

# specific modules
from mne.label import label_sign_flip
from mne.source_estimate import _pca_flip
from joblib import Memory, Parallel, delayed
import tqdm

from ieegTRFs.config import *

memory = Memory(location=".joblib_cache", verbose=0)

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
            
@memory.cache
def load_surface_info(subject):
    return mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')

@memory.cache
def load_source_space(subject):
    return mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)

@memory.cache
def load_trans(subject):
    return mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif')
            
def load_rvals(subject, band, model, is_random=False, is_reversed=False):
    model = f'{model}_REV' if is_reversed else model
    suffix = f'{model}_random' if is_random else model
    
    if is_random:
        fname = f'{RES_PATH}/{subject}/{subject}-{band}-{suffix}-R2-R2.pkl'
        if not os.path.exists(fname):
            print(f'{subject}: {suffix} in {band} band does not exist')
            return None
        with open(fname, 'rb') as f:
            rvals = pickle.load(f)
        return rvals
        
    else:
        fname = f'{RES_PATH}/{subject}/{subject}-{band}-{suffix}-R2-R2.npy'
        if not os.path.exists(fname):
            print(f'{subject}: {suffix} in {band} band does not exist')
            return None
        return np.load(fname)    

def load_trf(subject, band, model, is_random=False, is_reversed=False):
    
    model = f'{model}_REV' if is_reversed else model
    suffix = f'{model}_random' if is_random else model
    
    fname = f'{RES_PATH}/{subject}/{subject}-{band}-{suffix}-R2-TRF'
    
    with open(f'{fname}.pkl', 'rb') as f:
        TRF_model = pickle.load(f)
        
    return TRF_model

def _label_rvals(subject, rvals, lbl, surface_info, src, trans, morph, src_to,
                 mode=None, take=None):
    """
    Extracts r-values for a given label
    """
    evokedvals = mne.EvokedArray(data=np.expand_dims(rvals, 1), tmin=0.0, info=surface_info)
    stc = mne.stc_near_sensors(evokedvals, trans, subject, subjects_dir=subjects_dir, src=src, verbose=False)
    stc = morph.apply(stc)
    ltc = mne.extract_label_time_course(stc, lbl, src=src_to, mode=mode, allow_empty=True, verbose=False)

    if mode is None:
        maxvals = [
            np.nan if not np.any(lt != 0) else np.mean(lt[lt != 0]) if take == 'mean' else np.max(lt[lt != 0])
            for lt in ltc
        ]
        return maxvals
    
    return ltc
    
def extract_label_rvals(subject, band, model, lbl, surface_info, src, trans, morph, 
                          src_to, mode, take=None,
                          is_random=False):
    """
    extract rvalue for given label
    """

    rvals = load_rvals(subject, band, model, is_random)
    
    if rvals is None:
        return None

    if is_random:
        ltcs = Parallel(n_jobs=12, prefer='threads')(delayed(_label_rvals)(
            subject, rval, lbl, surface_info, src, trans, morph, src_to,
            mode, take)
            for rval in tqdm.tqdm(rvals))
        return ltcs
    
    else:
        ltc = _label_rvals(subject, rvals, lbl, surface_info, src, trans,
                           morph, src_to, mode, take)    
        return ltc
    
def _label_trf(subject, coef, lbl, surface_info, src, trans,
                   morph, src_to, mode, take):
    """
    extract trf for a given label
    
    coef: mne.EvokedArray()
    """    
    # map into source space
    stc = mne.stc_near_sensors(coef,
                               trans,
                               subject,
                               subjects_dir=subjects_dir,
                               src=src,
                               verbose=False)
    
    # morph to fsaverage
    stc = morph.apply(stc)
    
    # get label time-course
    data = mne.extract_label_time_course(stc, lbl, 
                                        src=src_to,
                                        mode=mode,
                                        allow_empty=True,
                                        verbose=False)[0]
    
    if mode == None:

        flip = label_sign_flip(lbl, src_to)
             
        # remove all the zeros
        zeroidx = []
        for vertex in range(data.shape[0]):
            if all(data[vertex,:]) == 0: # all zeros
                zeroidx.append(vertex)
        
        if len(zeroidx) == data.shape[0]:
            raise ValueError(f'No data in label {lbl.name} for subject {subject}') # pp had no sensors in label
        
        if len(zeroidx) > 0:
            data = np.delete(data, np.array(zeroidx),axis=0)
            flip = np.delete(flip, np.array(zeroidx),axis=0)
        
        # PCA
        tc = _pca_flip(flip, data)
        return tc
             
    else:
        return data
    
def _random_trf(subject, coef, lbl, surface_info, src, trans,
                   morph, src_to, mode, take, feature_index, tmin):
    """
    little wrapper for _label_trf that accepts a np array and transforms it to an Evoked
    before applying _label_trf extraction
    """
    ft = mne.EvokedArray(data=coef[:,feature_index-2,:].T, tmin=tmin, info=surface_info)
    return _label_trf(subject, ft, lbl, surface_info, src, trans,
                    morph, src_to, mode, take)
                
def extract_label_trf(subject, band, model, lbl, 
                      surface_info, src, trans, morph, src_to, 
                      mode, take, features, tmin=-0.1, is_random=False):
    """
    extracts the trf for a given label/subject/band
    """
    if features == None:
        raise ValueError('Supply features. Cannot extract label TRF without features')
    
    label_trfs = dict.fromkeys(features)
    TRF_model = load_trf(subject, band, model, is_random)
                    
    if is_random:
        print('Extracting random TRFs, this may take a while...')
        for ix,feature in enumerate(features):
            
            random_trfs = Parallel(n_jobs=12, prefer='threads')(
                delayed(_random_trf)(
                    subject, coef, lbl, surface_info, src, trans,
                    morph, src_to, mode, take, ix, tmin)
                for coef in tqdm.tqdm(TRF_model))
            
            label_trfs[feature] = random_trfs
            
    else:
        for idx, feature in enumerate(features):
            
            # ensure we are using the right surface
            tmp = TRF_model[feature]
            tmp.info = surface_info
            
            # get the individual time course
            trf = _label_trf(subject, tmp, lbl, surface_info,
                             src, trans, morph, src_to, mode,
                             take)
            label_trfs[feature] = trf
        
    return label_trfs    
            
            
     
    
