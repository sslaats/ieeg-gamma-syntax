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

import mne

from ieegTRFs.utils import lag_span
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_trf

import matplotlib.pyplot as plt
import seaborn as sns
from ieegTRFs.utils import _rgb
from scipy.signal import correlation_lags, find_peaks

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

electrode_list = []
for subj,df in electrode_positions.items():
    
    df['subject'] = [subj]*len(df)
    x,y,z = src[0]['rr'][df['vert'].values].T
    df['x'] = x
    df['y'] = y
    df['z'] = z
    electrode_list.append(df)

electrode_df = pd.concat(electrode_list)
colors = _rgb(electrode_df['x'], electrode_df['y'], electrode_df['z'])
electrode_df['r'] = colors[:,0]
electrode_df['g'] = colors[:,1]
electrode_df['b'] = colors[:,2]

electrode_df.reset_index(inplace=True)

# all used vertices
# needs to be changed!
#used_verts = np.concatenate([elec['vert'].values for _,elec in electrode_positions.items()])
#vertidx = np.array([list(src[0]['vertno']).index(v) for v in used_verts])
#locs = src[0]['rr'][used_verts]
#x,y,z = locs.T

#colors = _rgb(x,y,z)
#color_dict = {v: tuple(c) for v,c in zip(used_verts, colors)}

# %% visualize the time-courses and contrasts
# smoothing
smooth = True
# temporal smoothing window with a std of 50 milliseconds
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

times = lag_span(-0.1, 1.0, 128) / 128

lims={'delta': 0.005,
      'theta': 0.004,
      'nelson-gamma': 0.002}

for band in ['nelson-gamma']: #['delta', 'nelson-gamma', 'theta']:
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)
        
    # load also the main effects to select the right electrodes
    df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    # create the figure
    fig,axes = plt.subplots(nrows=4, ncols=4, figsize=(14,12), width_ratios=[1,1,1,0.5])
    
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
            
            ch_name = ch_data['ch_name']
            subject = ch_data['subject']
            
            # check if the coefficients weren't below zero in the main effects (stringent)
            tvals = df_main.loc[(df_main['subject'] == subject)&(df_main['ch_name'] == ch_name)&(df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
            
            # if any of the t-values is sub-zero, we will skip this electrode
            if any(tvals < 0):
                continue
                            
            high = ch_data[f'{splitted}-high-{splitter}']
            low = ch_data[f'{splitted}-low-{splitter}']
                                    
            dif = ch_data['difference']
            upper = ch_data['difference_random_upper']
            lower = ch_data['difference_random_lower']
            
            elec = electrode_positions[subject]
            vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
            
            sign_mask = np.array([True if (dif[i] >= upper[i]) or (dif[i] <= lower[i]) \
                                  else np.nan for i,_ in enumerate(dif)], dtype=float)
                
            if smooth:
                high = np.apply_along_axis(np.convolve, 0, high, win, 'same')
                low = np.apply_along_axis(np.convolve, 0, low, win, 'same')
                dif = np.apply_along_axis(np.convolve, 0, dif, win, 'same')
                                
            for ax in axes[ix,:-1]:
                ax.set_ylim(-lims[band], lims[band])
                ax.set_xmargin(0)
                ax.set_xlabel('Time (s)')
                ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5,zorder=0)
                
            ch_color = electrode_df.loc[(electrode_df['subject']==subject)&(electrode_df['ch_name']==ch_name)][['r', 'g', 'b']].values[0]

            # first, plot the low values
            nantrf = np.ones_like(low) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = low[np.where(sign_mask == 1)[0]]
            axes[ix,0].plot(times, low, color=ch_color,lw=1, alpha=0.5)
            axes[ix,0].plot(times, nantrf, color=ch_color, lw=3, alpha=0.7)
            axes[ix,0].plot(times, sign_mask*0.02, transform=axes[ix,0].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,0].set_title(f'{splitted}, low {splitter}')
            axes[ix,0].set_ylabel('Coef. (a.u.)')
            
            # then, plot the high values
            nantrf = np.ones_like(high) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = high[np.where(sign_mask == 1)[0]]
            axes[ix,1].plot(times, high, color=ch_color,lw=1, alpha=0.5)
            axes[ix,1].plot(times, nantrf, color=ch_color, lw=3, alpha=0.7)
            axes[ix,1].plot(times, sign_mask*0.02, transform=axes[ix,1].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,1].set_title(f'{splitted}, high {splitter}')
            axes[ix,1].set_ylabel('Coef. (a.u.)')
            #axes[ix,1].get_yaxis().set_visible(False)
            
            # last, plot the difference
            nantrf = np.ones_like(dif) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
            
            axes[ix,2].plot(times, dif, color=ch_color,lw=1, alpha=0.5)
            axes[ix,2].plot(times, nantrf, color=ch_color,lw=3, alpha=0.7)
            
            axes[ix,2].plot(times, sign_mask*0.02, transform=axes[ix,2].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,2].set_title(f'contrast (high {splitter} - low {splitter})')
            ax.set_ylabel(r'$\Delta$ coef. (a.u.)')
            
            if vert in used_verts:
                coord = vert.copy()+1
            else:
                coord = vert.copy()
            brain.add_foci(coord, hemi='lh',
                           color=ch_color, alpha=1,
                           scale_factor=1, coords_as_verts=True)
            used_verts.append(coord)
        
        brain.show_view(row=1, elevation=130)
        img=brain.screenshot()
        brain.close()
        
        axes[ix,3].imshow(img)
        axes[ix,3].set_axis_off()
               

    plt.suptitle(f'{band}')
    sns.despine()
    plt.tight_layout()
    
  #  if smooth:
 #       fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc-smooth.svg')
    # else:
    #     fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc.svg')
    
#%% here, we plot the same but we add the original TRF for the same electrodes
# this may take a while...

# smoothing
smooth = False # currently only works for gaussian

# temporal smoothing window with a std of 50 milliseconds
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

times = lag_span(-0.1, 1.0, 128) / 128

lims={'delta': 0.005,
      'theta': 0.004,
      'nelson-gamma': 0.003}

for band in ['nelson-gamma']: #['delta', 'nelson-gamma', 'theta']:
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)
        
    # load also the main effects to select the right electrodes
    df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    # create the figure
    splits = ['bottomup-surprisal', 'topdown-surprisal']
    fig,axes = plt.subplots(nrows=len(splits), ncols=5, figsize=(16,len(splits)*3), 
                            width_ratios=[1,1,1,1,0.5])
    
    for ix,split_type in enumerate(splits):
        trfs = results[split_type]
        
        splitted = split_type.split('-')[0]
        splitter = split_type.split('-')[1]
        
        axes[ix,0].set_xmargin(0)
        axes[ix,1].set_xmargin(0)
        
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
            
            ch_name = ch_data['ch_name']
            subject = ch_data['subject']
            
            # check if the coefficients weren't below zero in the main effects (stringent)
            tvals = df_main.loc[(df_main['subject'] == subject)&(df_main['ch_name'] == ch_name)&(df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
            
            # if any of the t-values is sub-zero, we will skip this electrode
            if any(tvals < 0):
                continue
                            
            high = ch_data[f'{splitted}-high-{splitter}']
            low = ch_data[f'{splitted}-low-{splitter}']
                                    
            dif = ch_data['difference']
            upper = ch_data['difference_random_upper']
            lower = ch_data['difference_random_lower']
            
            elec = electrode_positions[subject]
            vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
            
            sign_mask = np.array([True if (dif[i] >= upper[i]) or (dif[i] <= lower[i]) \
                                  else np.nan for i,_ in enumerate(dif)], dtype=float)
                
            if smooth:
                high = np.apply_along_axis(np.convolve, 0, high, win, 'same')
                low = np.apply_along_axis(np.convolve, 0, low, win, 'same')
                dif = np.apply_along_axis(np.convolve, 0, dif, win, 'same')
                
            # get the corresponding normal TRF
            # convert it back into the non-split model type
            main_fts = SPLIT_MAP[ch_data['model']]
            main_model_list = [k for k,f in FEATURES.items() if sorted(f) == sorted(main_fts + ['envelope', 'onset', 'wf'])]
            if len(main_model_list) == 1:
                main_model = main_model_list[0]
            else:
                print('more than one model found')
                break
            
            # load this trf              
            full_trf = load_trf(subject, band, main_model, is_random=False)
            
            # select the channel
            full_coef = np.squeeze(full_trf[splitted].pick([ch_name])._data)
            
            # smooth it
            if smooth:
                full_coef = np.apply_along_axis(np.convolve, 0, full_coef, win, 'same')
                       
            for ax in axes[ix,:-1]:
                ax.set_ylim(-lims[band], lims[band])
                ax.set_xmargin(0)
                ax.set_xlabel('Time (s)')
                ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5,zorder=0)
                
            ch_color = electrode_df.loc[(electrode_df['subject']==subject)&(electrode_df['ch_name']==ch_name)][['r', 'g', 'b']].values[0]
            
            # zero, plot the original TRF
            axes[ix,0].plot(times, full_coef, color=ch_color, lw=1, alpha=0.7)
            axes[ix,0].set_title(f'{splitted}, full')
            axes[ix,0].set_ylabel('Coef. (a.u.)')

            # first, plot the low values
            nantrf = np.ones_like(low) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = low[np.where(sign_mask == 1)[0]]
            axes[ix,1].plot(times, low, color=ch_color,lw=1, alpha=0.5)
            axes[ix,1].plot(times, nantrf, color=ch_color, lw=3, alpha=0.7)
            axes[ix,1].plot(times, sign_mask*0.02, transform=axes[ix,1].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,1].set_title(f'{splitted}, low {splitter}')
            #axes[ix,1].get_yaxis().set_visible(False)
            axes[ix,1].set_ylabel('Coef. (a.u.)')
            
            # then, plot the high values
            nantrf = np.ones_like(high) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = high[np.where(sign_mask == 1)[0]]
            axes[ix,2].plot(times, high, color=ch_color,lw=1, alpha=0.5)
            axes[ix,2].plot(times, nantrf, color=ch_color, lw=3, alpha=0.7)
            axes[ix,2].plot(times, sign_mask*0.02, transform=axes[ix,2].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,2].set_title(f'{splitted}, high {splitter}')
            axes[ix,2].set_ylabel('Coef. (a.u.)')
            #axes[ix,2].get_yaxis().set_visible(False)
            
            # last, plot the difference
            nantrf = np.ones_like(dif) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
            
            axes[ix,3].plot(times, dif, color=ch_color,lw=1, alpha=0.5)
            axes[ix,3].plot(times, nantrf, color=ch_color,lw=3, alpha=0.7)
        
            axes[ix,3].plot(times, sign_mask*0.02, transform=axes[ix,3].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.09)
            axes[ix,3].set_title(f'contrast (high {splitter} - low {splitter})')
            axes[ix,3].set_ylabel(r'$\Delta$ coef. (a.u.)')
            
            if vert in used_verts:
                coord = vert.copy()+1
            else:
                coord = vert.copy()
            brain.add_foci(coord, hemi='lh',
                           color=ch_color, alpha=1,
                           scale_factor=1, coords_as_verts=True)
            used_verts.append(coord)
        
        brain.show_view(row=1, elevation=130)
        img=brain.screenshot()
        brain.close()
        
        axes[ix,4].imshow(img)
        axes[ix,4].set_axis_off()
               
    #plt.suptitle(f'{band}')
    sns.despine()
    plt.tight_layout()
    
    if len(splits) < 4:
        if smooth:
            fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc-full-smooth-{"_".join(splits)}.svg')
        else:
            fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc-full-{"_".join(splits)}.svg')
    
    else:
        if smooth:
            fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc-full-smooth.svg')
        else:
            fig.savefig(f'{FIG_PATH}/{band}-trfs-split-contrast-loc-full.svg')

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

# %% this code visualizes the time-courses but does NOT check the original features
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
            
            subject = ch_data['subject']
            ch_name = ch_data['ch_name']
            
            ch_color = electrode_df.loc[(electrode_df['subject']==subject)&(electrode_df['ch_name']==ch_name)][['r', 'g', 'b']].values[0]

          #  elec = electrode_positions[ch_data['subject']]
         #   vert = elec.loc[elec['ch_name'] == ch_data['ch_name'], 'vert'].values[0]
            
            sign_mask = np.array([True if (dif[i] >= upper[i]) or (dif[i] <= lower[i]) \
                                  else np.nan for i,_ in enumerate(dif)], dtype=float)
            
            nantrf = np.ones_like(dif) * np.nan
            nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
            
            axes[ix,0].plot(times, dif, color=ch_color,lw=1, alpha=0.5)
            axes[ix,0].plot(times, nantrf, color=ch_color,lw=3, alpha=0.7)
            
            axes[ix,0].plot(times, sign_mask*0.02, transform=axes[ix,0].get_xaxis_transform(),
                          color='k', lw=4, alpha=0.07)
            
            if vert in used_verts:
                coord = vert.copy()+1
            else:
                coord = vert.copy()
            brain.add_foci(coord, hemi='lh',
                           color=ch_color, alpha=1,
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

    # load also the main effects to select the right electrodes
    df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')

    for ix,split_type in enumerate(['bottomup-surprisal', 'bottomup-entropy',
                                   'topdown-surprisal', 'topdown-entropy']):
        trfs = results[split_type]
        
        splitted = split_type.split('-')[0]
        splitter = split_type.split('-')[1]

        used_verts = []
        for ch_data in trfs:
            ch_name = ch_data['ch_name']
            subject = ch_data['subject']
                
            # check if the coefficients weren't below zero in the main effects (stringent)
            tvals = df_main.loc[(df_main['subject'] == subject)&
                                (df_main['ch_name'] == ch_name)&
                                (df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
            
            # if any of the t-values is sub-zero, we will skip this electrode
            if all(tvals > 0):
            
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
                
                ax[0].plot(times, high, color=ch_color,lw=2)
                ax[0].plot(times, low, color=ch_color,lw=2, ls='--')
                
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
                               color=ch_color, alpha=1,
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
        
    
#%% original function - contains also the stats! loads random trfs 
for band in ['delta', 'nelson-gamma', 'theta']:
    
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    fig,axes=plt.subplots(nrows=4,ncols=2, figsize=(9,12))
    
    ax_dict = {'bottomup-surprisal': [axes[0,0], axes[0,1]],
               'bottomup-entropy': [axes[1,0], axes[1,1]],
               'topdown-surprisal': [axes[2,0], axes[2,1]],
               'topdown-entropy': [axes[3,0], axes[3,1]]
               }
       
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
        
    # add split type column
    # create a column with the split type
    df_band['split_type'] = np.zeros((len(df_band)))
    for model in df_band['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        df_band.loc[df_band['model']==model, 'split_type'] = [split_type]*len(df_band.loc[df_band['model']==model])

    signi = df_band.loc[df_band['pvalue'] <= 0.05]
    
    for subject in signi['subject'].unique():
        
        subj = signi.loc[signi['subject'] == subject]
        elec = electrode_positions[subject]
        
        for model in subj['model'].unique():
            
            mdl = subj.loc[subj['model'] == model]
            
            # load TRF & random
            trf = load_trf(subject, band, model)
            rand = load_trf(subject, band, model, is_random=True)
            
            for ix,ch_row in mdl.iterrows():
                ax = ax_dict[ch_row['split_type']]
                
                splitter =  ch_row['split_type'].split('-')[1]
                splitted = ch_row['split_type'].split('-')[0]
                  
                # get index of channel
                ch_name = ch_row['ch_name']
                ch_ix = trf.info['ch_names'].index(ch_name)
                vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
                                
                ##### differences per time-point #####
                # high feature, low feature
                high = trf.coef_[:,-2,ch_ix]
                low = trf.coef_[:,-1,ch_ix]
                
                # random equivalents
                rand_high = [r[:,-2,ch_ix] for r in rand]
                rand_low = [r[:,-1,ch_ix] for r in rand]
                
                # we do some t-tests to see *when* these features are different
                # we take the difference and see when they are in the
                # upper or lower 2.5% of the distribution
                diff = high-low
                rand_diff = np.array([h-l for h,l in zip(rand_high, rand_low)])
                rand_diff = rand_diff.T
                
                # get the 95% confidence interval
                # significance bar: if t >= np.percentile(t_rand, 95)
                sign_mask = np.array([True if (diff[i] >= np.percentile(rand_diff[i,:], 97.5)) or (diff[i] <= np.percentile(rand_diff[i,:], 2.5))  else np.nan for i,_ in enumerate(trf.times)],dtype=float)
               
                ylim = 0.004
                # first, the TRF differences
                ax[0].set_xmargin(0)
                ax[0].set_ylim((-ylim, ylim))
                ax[0].plot(trf.times, low, color=ch_color,lw=1, alpha=0.5)
                
                # nan trf for significance
                low_nan = np.ones_like(low) * np.nan
                low_nan[np.where(sign_mask == 1)[0]] = low[np.where(sign_mask == 1)[0]]
                ax[0].plot(trf.times, low_nan, color=ch_color, lw=3, alpha=0.7)
                
                ax[0].axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
                ax[0].plot(trf.times, sign_mask*0.02, transform = ax[0].get_xaxis_transform(),
                        color='k', lw=4, alpha=0.07)  
                ax[0].set_xlabel('Time (s)')
                ax[0].set_ylabel('Coef. (a.u.)')
                ax[0].set_title(f'{splitted}, low {splitter}')
                
                ax[1].set_xmargin(0)
                ax[1].set_ylim((-ylim, ylim))
                ax[1].plot(trf.times, high, color=ch_color,lw=1, alpha=0.5)
                
                # nan trf for significance
                high_nan = np.ones_like(low) * np.nan
                high_nan[np.where(sign_mask == 1)[0]] = high[np.where(sign_mask == 1)[0]]
                ax[1].plot(trf.times, high_nan, color=ch_color, lw=3, alpha=0.7)
                ax[1].axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
                ax[1].plot(trf.times, sign_mask*0.02, transform = ax[1].get_xaxis_transform(),
                        color='k', lw=4, alpha=0.07)
                ax[1].set_xlabel('Time (s)')
                ax[1].set_ylabel('Coef. (a.u.)')
                ax[1].set_title(f'{splitted}, high {splitter}')
                
                
        #        plt.suptitle(f'{ch_row["ch_name"]} ({subject}), {band}, {ch_row["split_type"]}')
    plt.suptitle(band)
    sns.despine()
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-split-trfs-rgb.svg')
    

    
