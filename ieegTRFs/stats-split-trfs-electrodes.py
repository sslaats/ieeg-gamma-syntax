# -*- coding: utf-8 -*-
"""
Created on Thu Nov 13 13:13:40 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy
from scipy.signal import correlate, correlation_lags, find_peaks

from joblib import Parallel, delayed

import mne
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import lag_span

import matplotlib.pyplot as plt
from scipy.stats import percentileofscore

#%% helper function
def crosscorrelate_split_trfs(high_trf, low_trf):
    lags_xcorr = correlation_lags(len(high_trf), len(low_trf), mode='same')
    
    # standardize the input
    high_trf = scipy.stats.zscore(high_trf, axis=0, ddof=0)
    low_trf = scipy.stats.zscore(low_trf, axis=0, ddof=0)
    
    # perform correlation for every participant
    xcorr = np.array([correlate(hi, lo, mode='same') for hi,lo in zip(high_trf, low_trf)])
    
    # scale by number of time-points
    n = len(high_trf)
    xcorr /= n
        
    mean_xcorr = np.mean(xcorr, axis=0)
    
    # take the most frequent peak
    peaks = find_peaks(mean_xcorr, height=0)
    if len(peaks[0]) == 0:
        return None, xcorr, mean_xcorr, lags_xcorr # no peaks
    
    if len(peaks[0]) > 1:
        # more than one peak, find the highest one
        max_idx = list(peaks[1]['peak_heights']).index(max(peaks[1]['peak_heights']))
        peak = peaks[0][max_idx]
    else:
        peak = int(np.squeeze(peaks[0]))
        
    return peaks[0], xcorr, mean_xcorr, lags_xcorr
        

# %% plot some TRFs separately
for band in ['delta', 'nelson-gamma', 'theta']:
       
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
        
        for model in subj['model'].unique():
            
            mdl = subj.loc[subj['model'] == model]
            
            # load TRF & random
            trf = load_trf(subject, band, model)
            rand = load_trf(subject, band, model, is_random=True)
            
            for ix,ch_row in mdl.iterrows():
                splitter =  ch_row['split_type'].split('-')[1]
                splitted = ch_row['split_type'].split('-')[0]
                  
                # get index of channel
                ch_ix = trf.info['ch_names'].index(ch_row['ch_name'])
                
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
               
                
                ##### latency changes #####
                # cross-correlation
                lags_xcorr = correlation_lags(len(high), len(low), mode='same')
                corr = correlate(high, low, mode='same')
                #corr /= np.max(np.abs(corr))
                                
                rand_corr = Parallel(n_jobs=-1, prefer='threads')(delayed(correlate)(
                    hi,lo, mode='same') for hi,lo in zip(rand_high, rand_low))
                
               # rand_corr = [r/np.max(np.abs(r)) for r in rand_corr]
                rand_corr = np.array(rand_corr)
                
                # plot the values
                fig,ax=plt.subplots(figsize=(9,3),ncols=2)
                
                # first, the TRF differences
                ax[0].set_xmargin(0)
                
                ax[0].plot(trf.times, high, color='tomato',lw=2)
                ax[0].plot(trf.times, low, color='cornflowerblue',lw=2, ls='--')
                ax[0].axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
                ax[0].plot(trf.times, sign_mask*0.02, transform = ax[0].get_xaxis_transform(),
                        color='k', lw=4)
                
                ax[0].set_xlabel('Time (s)')
                ax[0].set_ylabel('Coef. (a.u.)')
                
                ax[0].legend(labels=[f'High {splitter}',f'Low {splitter}'], frameon=False, loc='upper right')
                
                # then, the crosscorrelation
                upper = np.array([np.percentile(rand_corr[:,i], 97.5) for i in range(len(lags_xcorr))])
                lower = np.array([np.percentile(rand_corr[:,i], 2.5) for i in range(len(lags_xcorr))])
                
                ax[1].set_xmargin(0)
                ax[1].fill_between(lags_xcorr/128, lower, upper, alpha=0.3, color='grey')
                ax[1].plot(lags_xcorr/128,corr)
                
                # peaks 
                peaks = find_peaks(np.abs(corr), height=0)[0]
                
                for peak in peaks:
                    if corr[peak] >= upper[peak] or (corr[peak] <= lower[peak]):
                        ax[1].scatter(np.array(lags_xcorr/128)[peak], corr[peak], marker='*', 
                                      color='darkorange', zorder=2)
                
                ax[1].set_xlabel('Lag (s)')
                ax[1].set_ylabel('Cross-correlation')
                
                plt.suptitle(f'{ch_row["ch_name"]} ({subject}), {band}, {ch_row["split_type"]}')
                sns.despine()
                plt.tight_layout()
                
                # sorted by ch_name
                fig.savefig(f'{FIG_PATH}/split-trfs/{band}-{ch_row["split_type"]}-{ch_row["ch_name"]}-{subject}-rand.svg')
                

# %% now we plot them together
from ieegTRFs.utils import _rgb

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

# all used vertices
used_verts = np.concatenate([elec['vert'].values for _,elec in electrode_positions.items()])
vertidx = np.array([list(src[0]['vertno']).index(v) for v in used_verts])
locs = src[0]['rr'][used_verts]
x,y,z = locs.T

colors = _rgb(x,y,z)
color_dict = {v: tuple(c) for v,c in zip(used_verts, colors)}

# %% let's create a little brain with the correct colors

fig,ax=plt.subplots(figsize=(4,5))

brain = mne.viz.Brain(
                    'fsaverage',
                        "lh",
                        "inflated",
                        subjects_dir=subjects_dir,
                        cortex='gainsboro', #"classic",
                        alpha=1,
                        background="white",
                        views=['lateral', 'medial'],
                        size=(1600, 3200),
                        title=feature,
                        silhouette=True
                    )

brain.add_annotation('aparc', borders=True, color='white')

for vert,color in color_dict.items():
    brain.add_foci(vert, hemi='lh', 
                   color=color, alpha=1, 
                   scale_factor=0.7,
                   coords_as_verts=True
                   )

brain.show_view(row=1, elevation=130)
img = brain.screenshot()
brain.close()

ax.imshow(img)
ax.set_axis_off()
fig.savefig(f'{FIG_PATH}/electrode_positions_fsaverage-rgb.svg')   


# %%

for band in ['delta', 'nelson-gamma', 'theta']:
    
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
                ax[0].plot(trf.times, low, color=color_dict[vert],lw=1, alpha=0.5)
                
                # nan trf for significance
                low_nan = np.ones_like(low) * np.nan
                low_nan[np.where(sign_mask == 1)[0]] = low[np.where(sign_mask == 1)[0]]
                ax[0].plot(trf.times, low_nan, color=color_dict[vert], lw=3, alpha=0.7)
                
                ax[0].axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
                ax[0].plot(trf.times, sign_mask*0.02, transform = ax[0].get_xaxis_transform(),
                        color='k', lw=4, alpha=0.07)  
                ax[0].set_xlabel('Time (s)')
                ax[0].set_ylabel('Coef. (a.u.)')
                ax[0].set_title(f'{splitted}, low {splitter}')
                
                ax[1].set_xmargin(0)
                ax[1].set_ylim((-ylim, ylim))
                ax[1].plot(trf.times, high, color=color_dict[vert],lw=1, alpha=0.5)
                
                # nan trf for significance
                high_nan = np.ones_like(low) * np.nan
                high_nan[np.where(sign_mask == 1)[0]] = high[np.where(sign_mask == 1)[0]]
                ax[1].plot(trf.times, high_nan, color=color_dict[vert], lw=3, alpha=0.7)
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
                # sorted by ch_name
          #      fig.savefig(f'{FIG_PATH}/split-trfs/{band}-{ch_row["split_type"]}-{ch_row["ch_name"]}-{subject}-rand.svg')
                
                

