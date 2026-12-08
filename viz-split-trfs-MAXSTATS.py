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

# all used vertices for color mapping and indexing
electrode_df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/electrodes-locs-affine-rgb.csv')
plt.rcParams['font.size'] = 22

brain_kwargs = dict(cortex ='gainsboro',
                    alpha=1,
                    background="white",
                    views=['lateral', 'medial'],
                    size=(1600, 3200),
                    silhouette=True,
                    units='m')

band = 'nelson-gamma'
save = True

# smoothing
smooth = False # set to false for correlations and Supplementary Figure

# temporal smoothing window with a std of 50 milliseconds
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

times = lag_span(-0.1, 1.0, 128) / 128

if smooth:
    lims={'nelson-gamma': (-0.0012, 0.002)}
else:
    lims={'nelson-gamma': (-0.002, 0.003)} 

#%%# visualize the time-courses and contrasts (Figure 8?)
# adding the original TRF for these electrodes
with open(f'{RES_PATH}/{band}-trfs-split-random-results-MAX.pkl', 'rb') as f:
    results = pickle.load(f)
    
# load also the main effects to select the right electrodes
df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')

# create the figure
splits = ['bottomup-surprisal', 'topdown-surprisal']

#%% create the figure
fig,axes = plt.subplots(nrows=len(splits), ncols=5, figsize=(27,len(splits)*7.2), 
                        width_ratios=[1,1,1,1, 0.5])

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
        "pial",
        subjects_dir=subjects_dir,
        **brain_kwargs,
        title=split_type)
    
    for ch_data in trfs:
        
        ch_name = ch_data['ch_name']
        subject = ch_data['subject']
        
        # check if the coefficients weren't below zero in the main effects (stringent)
       # tvals = df_main.loc[(df_main['subject'] == subject)&(df_main['ch_name'] == ch_name)&(df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
        
        # if any of the t-values is sub-zero, we will skip this electrode
      #  if any(tvals < 0):
      #      continue
                        
        high = ch_data[f'{splitted}-high-{splitter}']
        low = ch_data[f'{splitted}-low-{splitter}']
                                
        dif = ch_data['difference']
        upper = ch_data['difference_random_upper']
        lower = ch_data['difference_random_lower']
        
        elec = electrode_df.loc[electrode_df['subject']==subject]
        coord = elec.loc[elec['ch_name'] == ch_name, ['x', 'y', 'z']].values
        ch_color = elec.loc[elec['ch_name'] == ch_name, ['r', 'g','b']].values
        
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
            ax.set_ylim(lims[band][0], lims[band][1])
            ax.set_xmargin(0)
            ax.set_xlabel('Time (s)')
            ax.axhline(y=0, color='grey', ls='--', lw=2, alpha=0.5,zorder=0)
            
            # zero, plot the original TRF
            
            
        axes[ix,0].plot(times, full_coef, color=ch_color, lw=2, alpha=0.7)
        axes[ix,0].set_title(f'{splitted}\nfull')
        axes[ix,0].set_ylabel('Coef. (a.u.)')
        axes[ix,0].text(x=-0.4, y=lims[band][1]+0.0005, s=['A', 'B', 'C', 'D'][ix],
                        fontsize='x-large')
    
        # first, plot the low values
        nantrf = np.ones_like(low) * np.nan
        nantrf[np.where(sign_mask == 1)[0]] = low[np.where(sign_mask == 1)[0]]
        axes[ix,1].plot(times, low, color=ch_color,lw=2, alpha=0.5)
        axes[ix,1].plot(times, nantrf, color=ch_color, lw=5, alpha=0.7)
        axes[ix,1].plot(times, sign_mask*0.02, transform=axes[ix,1].get_xaxis_transform(),
                      color='k', lw=6, alpha=0.09)
        axes[ix,1].set_title(f'{splitted}\nlow {splitter}')
        axes[ix,1].get_yaxis().set_visible(False)
        axes[ix,1].set_ylabel('Coef. (a.u.)')
        
        # then, plot the high values
        nantrf = np.ones_like(high) * np.nan
        nantrf[np.where(sign_mask == 1)[0]] = high[np.where(sign_mask == 1)[0]]
        axes[ix,2].plot(times, high, color=ch_color,lw=2, alpha=0.5)
        axes[ix,2].plot(times, nantrf, color=ch_color, lw=5, alpha=0.7)
        axes[ix,2].plot(times, sign_mask*0.02, transform=axes[ix,2].get_xaxis_transform(),
                      color='k', lw=6, alpha=0.09)
        axes[ix,2].set_title(f'{splitted}\nhigh {splitter}')
        axes[ix,2].set_ylabel('Coef. (a.u.)')
        axes[ix,2].get_yaxis().set_visible(False)
        
        # last, plot the difference
        nantrf = np.ones_like(dif) * np.nan
        nantrf[np.where(sign_mask == 1)[0]] = dif[np.where(sign_mask == 1)[0]]
        
        axes[ix,3].plot(times, dif, color=ch_color,lw=2, alpha=0.5)
        axes[ix,3].plot(times, nantrf, color=ch_color,lw=5, alpha=0.7)
    
        axes[ix,3].plot(times, sign_mask*0.02, transform=axes[ix,3].get_xaxis_transform(),
                      color='k', lw=6, alpha=0.09)
        axes[ix,3].set_title(f'contrast\n(high {splitter} - low {splitter})')
        axes[ix,3].set_ylabel(r'$\Delta$ coef. (a.u.)')
        axes[ix,3].get_yaxis().set_visible(False)
        
        brain.add_foci(coord, hemi='lh',
                       color=ch_color, alpha=1,
                       scale_factor=1, coords_as_verts=False)

    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
    img=brain.screenshot()
    brain.close()
    
    axes[ix,4].imshow(img)
    axes[ix,4].set_axis_off()
           
sns.despine()
plt.tight_layout()
 
#%%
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

# %% Correlations between high/low and intact response
corr_res = {split:{} for split in splits}

for ix,split_type in enumerate(splits):
    trfs = results[split_type]
    
    splitted = split_type.split('-')[0]
    splitter = split_type.split('-')[1]
    
    high_corr = []
    high_pval = []
    
    low_corr = []
    low_pval = []
        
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
        
        elec = electrode_df.loc[electrode_df['subject']==subject]
        coord = elec.loc[elec['ch_name'] == ch_name, ['x', 'y', 'z']].values
        ch_color = elec.loc[elec['ch_name'] == ch_name, ['r', 'g','b']].values
        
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
                   
        # now we correlate
        high_corr.append(scipy.stats.pearsonr(full_coef, high)[0])
        high_pval.append(scipy.stats.pearsonr(full_coef, high)[1])
        
        low_corr.append(scipy.stats.pearsonr(full_coef, low)[0])
        low_pval.append(scipy.stats.pearsonr(full_coef, low)[1])
        
    corr_res[split_type]['high'] = {'statistic': high_corr, 'pvalue': high_pval}
    corr_res[split_type]['low'] = {'statistic': low_corr, 'pvalue': low_pval}
                
    print(split_type)
    print(f'High correlations - mean: {np.round(np.mean(high_corr), 2)}, std: {np.round(np.std(high_corr),2)}')
    print(f'Low correlations - mean: {np.round(np.mean(low_corr), 2)}, std: {np.round(np.std(low_corr),2)}')
    print(f'Difference: {scipy.stats.ttest_rel(high_corr,low_corr)}')





