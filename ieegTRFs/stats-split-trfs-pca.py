# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 14:18:22 2025

@author: slaats
"""
import numpy as np
import pandas as pd
import pickle
import scipy
from sklearn.decomposition import PCA

from ieegTRFs.utils import lag_span
from ieegTRFs.config import *

import matplotlib.pyplot as plt
import seaborn as sns
from ieegTRFs.utils import _rgb
from scipy.signal import correlation_lags, find_peaks

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

# all used vertices
used_verts = np.concatenate([elec['vert'].values for _,elec in electrode_positions.items()])
vertidx = np.array([list(src[0]['vertno']).index(v) for v in used_verts])
locs = src[0]['rr'][used_verts]
x,y,z = locs.T

colors = _rgb(x,y,z)
color_dict = {v: tuple(c) for v,c in zip(used_verts, colors)}

# %% let's try to get some PCAs
times = lag_span(-0.1, 1.0, 128) / 128

for band in ['delta', 'nelson-gamma', 'theta']:
    
    fig,axes=plt.subplots(ncols=3, nrows=4, figsize=(9,12)) # , sharex=True, sharey=True
    
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)
        
    for ix,split_type in enumerate(['bottomup-surprisal', 'bottomup-entropy',
                                   'topdown-surprisal', 'topdown-entropy']):
        trfs = results[split_type]
        ax = axes[ix,:]
        
        splitted = split_type.split('-')[0]
        splitter = split_type.split('-')[1]
        
        # pca of the lows
        lows = np.array([tr[f'{splitted}-low-{splitter}'] for tr in trfs]).T
        lows_pca = PCA(n_components=1)
        lows_pca.fit(lows)
        low_scores = lows_pca.score_samples(lows)
        H = lows_pca.fit_transform(lows)
        ax[0].set_xmargin(0)
        ax[0].plot(times, H, color='cornflowerblue')
            
        # pca of the highs
        highs = np.array([tr[f'{splitted}-high-{splitter}'] for tr in trfs]).T
        high_pca = PCA(n_components=1)
        high_pca = high_pca.fit(highs)
        high_scores = high_pca.score_samples(highs)
        H = high_pca.fit_transform(highs)
        
        ax[0].plot(times, H, color='orangered')
        ax[1].set_title(split_type)
        ax[1].set_xmargin(0)
        ax[1].hist(low_scores,color='cornflowerblue', alpha=0.6, bins=np.linspace(50,250,20))
        ax[1].hist(high_scores, color='orangered', alpha=0.6, bins=np.linspace(50,250,20))

        
        # pca of the difference
        dif_pca = PCA(n_components=1)
        difs = np.array([tr['difference'] for tr in trfs]).T
        dif_pca.fit(difs)
        dif_scores = lows_pca.score_samples(difs)
        ax[1].hist(dif_scores, color='goldenrod', alpha=0.6,bins=np.linspace(50,250,20))
        
        H = dif_pca.fit_transform(difs)
        ax[2].set_xmargin(0)
        ax[2].plot(times, H, color='goldenrod')
        
        # throw all of them on one pile and see what happens
        #same_pca = PCA(n_components=2)   
        #both = np.concatenate([lows, highs],axis=1)
        #same_pca.fit(both)
        #H = same_pca.fit_transform(both)
        #ax[3].set_xmargin(0)
        #ax[3].plot(H)
        ax[0].set_ylim(-0.006, 0.006)
        ax[2].set_ylim(-0.01, 0.01)
        
    plt.suptitle(band)
    plt.tight_layout()
    sns.despine()
    fig.savefig(f'{FIG_PATH}/{band}-split-trfs-pca.svg')
    
#%% HERE: determine which electrodes have the highest reconstruction accuracy for each component

#%% visualize the differences between the time-courses & add the locations
times = lag_span(-0.1, 1.0, 128) / 128

lims={'delta': 0.005,
      'theta': 0.004,
      'nelson-gamma': 0.003}

for band in ['delta', 'nelson-gamma', 'theta']:
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    # create the figure
    fig,axes = plt.subplots(nrows=4, ncols=2, figsize=(6.75,12))
    
    for ix,split_type in enumerate(['bottomup-surprisal', 'bottomup-entropy',
                                   'topdown-surprisal', 'topdown-entropy']):
        trfs = results[split_type]
        
        splitted = split_type.split('-')[0]
        splitter = split_type.split('-')[1]
        
        axes[ix,0].set_xmargin(0)
        
        # brain for the electrode positions
        brain = mne.viz.Brain(
            'fsaverage',
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex='gainsboro',
            alpha=1,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=split_type,
            silhouette=True)
 
        brain.add_annotation('aparc', borders=True, color='white')
        
        used_verts = []
        for ch_data in trfs:
            dif = ch_data['difference']
            upper = ch_data['difference_random_upper']
            lower = ch_data['difference_random_lower']
            
            elec = electrode_positions[ch_data['subject']]
            vert = elec.loc[elec['ch_name'] == ch_data['ch_name'], 'vert'].values[0]
            
            sign_mask = np.array([True if (dif[i] >= upper[i]) or (dif[i] <= lower[i]) \
                                  else np.nan for i,_ in enumerate(dif)], dtype=float)
            
            nantrf = np.ones_like(dif) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
            
            axes[ix,0].plot(times, dif, color=color_dict[vert],lw=1, alpha=0.5)
            axes[ix,0].plot(times, nantrf, color=color_dict[vert],lw=3, alpha=0.7)
            
            axes[ix,0].plot(times, sign_mask*0.02, transform=axes[ix,0].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.07)
            
            if vert in used_verts:
                coord = vert.copy()+1
            else:
                coord = vert.copy()
            brain.add_foci(coord, hemi='lh',
                           color=color_dict[vert], alpha=1,
                           scale_factor=1, coords_as_verts=True)
            used_verts.append(coord)
        
        brain.show_view(row=1, elevation=130)
        img=brain.screenshot()
        brain.close()
        
        axes[ix,1].imshow(img)
        axes[ix,1].set_axis_off()
        
        axes[ix,0].set_ylim(-lims[band], lims[band])
        axes[ix,0].set_title(split_type)
        axes[ix,0].set_xlabel('Time (s)')
        axes[ix,0].set_ylabel(r'$\Delta$ coef. (a.u.)')
        

    plt.suptitle(f'High - low contrast ({band})')
    sns.despine()
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast.svg')
    
# %% separate plots with sensor locations
times = lag_span(-0.1, 1.0, 128) / 128

lims={'delta': 0.005,
      'theta': 0.004,
      'nelson-gamma': 0.003}

lags_xcorr = None

for band in ['delta', 'nelson-gamma', 'theta']:
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)

    
    for ix,split_type in enumerate(['bottomup-surprisal', 'bottomup-entropy',
                                   'topdown-surprisal', 'topdown-entropy']):
        trfs = results[split_type]
        
        splitted = split_type.split('-')[0]
        splitter = split_type.split('-')[1]
        
        axes[ix,0].set_xmargin(0)
        
        used_verts = []
        for ch_data in trfs:
            dif = ch_data['difference']
            
            high = ch_data[f'{splitted}-high-{splitter}']
            low = ch_data[f'{splitted}-low-{splitter}']
            
         
            upper = ch_data['difference_random_upper']
            lower = ch_data['difference_random_lower']
            
            elec = electrode_positions[ch_data['subject']]
            vert = elec.loc[elec['ch_name'] == ch_data['ch_name'], 'vert'].values[0]
            
            sign_mask = np.array([True if (dif[i] >= upper[i]) or (dif[i] <= lower[i]) \
                                  else np.nan for i,_ in enumerate(dif)], dtype=float)
            
            nantrf = np.ones_like(dif) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
            
            # plot the values
            fig,ax=plt.subplots(figsize=(9,3),ncols=3, width_ratios=[1,1,0.4])
            
            # first, the TRF differences
            ax[0].set_xmargin(0)
            
            ax[0].plot(times, high, color=color_dict[vert],lw=2)
            ax[0].plot(times, low, color=color_dict[vert],lw=2, ls='--')
            
            ax[0].legend(labels=[f'High {splitter}',f'Low {splitter}'], frameon=False, loc='upper right')
            
            ax[0].axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5,zorder=0)
            ax[0].plot(times, sign_mask*0.02, transform = ax[0].get_xaxis_transform(),
                    color='k', lw=4)
            
            ax[0].set_xlabel('Time (s)')
            ax[0].set_ylabel('Coef. (a.u.)')
            ax[0].set_ylim(-lims[band], lims[band])
            #ax[0].set_title(f'{splitted} for high and low {splitter}')
            
            # cross-correlation
            if type(lags_xcorr) != np.ndarray:
                lags_xcorr = correlation_lags(len(high), len(low), mode='same') / 128
                
            upper = ch_data['xcorr_random_upper']
            lower = ch_data['xcorr_random_lower']
            corr = ch_data['xcorr']
                
            ax[1].set_xmargin(0)
            ax[1].fill_between(lags_xcorr, lower, upper, alpha=0.3, color='grey')
            ax[1].plot(lags_xcorr, corr)
            
            # peaks
            peaks = find_peaks(np.abs(corr), height=0)[0]
            
            for peak in peaks:
                if corr[peak] >= upper[peak] or (corr[peak] <= lower[peak]):
                    ax[1].scatter(lags_xcorr[peak], corr[peak], marker='*', 
                                  color='darkorange', zorder=2)
                    
            ax[1].set_xlabel('Lag (s)')
            ax[1].set_ylabel('Cross-correlation')
                        
            # brain for the electrode positions
            brain = mne.viz.Brain(
                'fsaverage',
                "lh",
                "inflated",
                subjects_dir=subjects_dir,
                cortex='gainsboro',
                alpha=1,
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 3200),
                title=split_type,
                silhouette=True)
     
            brain.add_annotation('aparc', borders=True, color='white')
            
            coord = vert.copy()
            brain.add_foci(coord, hemi='lh',
                           color=color_dict[vert], alpha=1,
                           scale_factor=1, coords_as_verts=True)
        
            brain.show_view(row=1, elevation=130)
            img=brain.screenshot()
            brain.close()
        
            ax[2].imshow(img)
            ax[2].set_axis_off()
                    
            plt.suptitle(f'{ch_data["ch_name"]} ({ch_data["subject"]}), {band}, {split_type}')
            sns.despine()
            plt.tight_layout()
            
            # sorted by ch_name
            fig.savefig(f'{FIG_PATH}/split-trfs-color/{band}-{split_type}-{ch_data["ch_name"]}-{ch_data["subject"]}-rgb.svg')
    
    
