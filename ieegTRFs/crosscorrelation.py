# -*- coding: utf-8 -*-
"""
Created on Thu Jul 24 14:15:35 2025

@author: slaats
"""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import mne
import pickle
import scipy
import ast

from joblib import Parallel, delayed
from ieegTRFs.config import *
from ieegTRFs.ieeg import *
from ieegTRFs.stats import rvals_split_against_random
from ieegTRFs.utils import lag_span

# progress bar
import tqdm
from tqdm_joblib import tqdm_joblib

# %%
from scipy.signal import correlate, correlation_lags, find_peaks

# %% settings
lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# %% load the surface info and trans
SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False) for subject in SUBJECTS}

# load the labels
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)


# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

 # compute source maps for all subjects
morphs = {
     subject: mne.compute_source_morph(
         src=source_spaces[subject],
         subject_from=subject,
         subject_to='fsaverage',
         src_to=src_to,
         subjects_dir=subjects_dir,
         verbose=False
     )
     for subject in SUBJECTS
 }

# %% delta band
###################### STSda, topdown by surprisal ############################
def crosscorrelate_split_trfs(high_trf, low_trf):
    lags_xcorr = correlation_lags(high_trf.shape[1], low_trf.shape[1], mode='same')
    
    # standardize the input
    high_trf = scipy.stats.zscore(high_trf, axis=1, ddof=0)
    low_trf = scipy.stats.zscore(low_trf, axis=1, ddof=0)
    
    # perform correlation for every participant
    xcorr = np.array([correlate(hi, lo, mode='same') for hi,lo in zip(high_trf, low_trf)])
    
    # scale by number of time-points
    n = high_trf.shape[1]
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
        


mode = None
take = None
bands = ['delta', 'theta']
for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    
    # TEMPORARY
    # load the R2-values - this csv gives info about the relevant subjects
    rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
    df_rvals = pd.read_csv(rvals_fname)
    
    band_results = []
    
    for parcel in df_band['label'].unique():
        
        # TEMPORARY
        parcel_rvals = df_rvals[df_rvals['label'] == parcel]
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        
        # extract parcel data
        # !!!!! change parcel back to label
        parcel_data = df_band.loc[df_band['label'] == parcel]
        
        label_trfs = {}
        
        for model in parcel_data['model'].unique():
            
            model_data = parcel_data.loc[parcel_data['model'] == model]
            
            df = model_data['df'].unique()
            if len(df) > 1:
                raise ValueError('One test cannot have multiple degrees of freedom, check code')
            
            # we put the critical value at slightly higher than p = 0.05
            # then we test whether the observed t-distribution is significantly
            # higher than that
            critical_tvalue = abs(scipy.stats.t.ppf(0.05, df[0]))
        
            # check significance of the tvalues
            t_observed = model_data['statistic'].values 
            
            if np.mean(t_observed) >= critical_tvalue:
                
                # load the trfs for that band and model
                subs = ast.literal_eval(model_data['subjects'].unique()[0])
                lbl = next(lbl for lbl in labels if lbl.name == parcel)
                
                # get the split features present in the model
                split_fts = FEATURES_SPLIT[model][-2:]
                
                # get the trfs
                trfs = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
                    subject, band, model, lbl, surface_infos[subject],
                    source_spaces[subject], transes[subject], morphs[subject],
                    src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=False)
                    for subject in subs)
                
                # perform the cross-correlation
                high = np.array([trf[split_fts[0]] for trf in trfs])
                low = np.array([trf[split_fts[1]] for trf in trfs])
                
                #### you were here ####
                peak, xcorr, mean_xcorr, lags_xcorr = crosscorrelate_split_trfs(high, low)
                        
                # now do the same for the random models to establish significance
                # cross-correlate the random splits too
                # load the random trfs
                trf_rand_list = []
                for subject in subs:
                    trf_rand_list.append(extract_label_trf(subject, band, model, lbl, surface_infos[subject],
                                                 source_spaces[subject], transes[subject], morphs[subject],
                                                 src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=True))
                 
                # reshape the random values
                
                
                # and do this randomly
                rand_results = Parallel(n_jobs=-1, prefer='threads')(delayed(crosscorrelate_split_trfs)(
                    np.vstack([trf_rand_list[subix][split_fts[0]][randi] for subix in range(len(subs))]),
                    np.vstack([trf_rand_list[subix][split_fts[1]][randi] for subix in range(len(subs))]))
                    for randi in range(100))

                # we create a 95% confidence interval for the means
                rand_means = np.vstack([r[2] for r in rand_results if r[2] is not None])
                upper = np.percentile(rand_means, 97.5, axis=0)
                lower = np.percentile(rand_means, 2.5, axis=0)
                            
                # visualize it
                fig,ax=plt.subplots(figsize=(3,2.33))
                ax.margins(x=0)
                
                # visualize the random ones
              #  for rand_xcorr in rand_results:
                  #  rand_peak, rand_x, rand_mean, rand_lags = rand_xcorr
               #     ax.plot(lags_xcorr/128, rand_xcorr[2], alpha=0.5, color='grey')
                #    ax.scatter(np.array(lags_xcorr/128)[rand_xcorr[0]], rand_xcorr[2][rand_xcorr[0]], marker='*', color='grey',zorder=2, alpha=0.7)
                                
                ax.fill_between(lags_xcorr/128, lower, upper, alpha=0.3, color='grey')
                
                ax.plot(lags_xcorr/128,mean_xcorr)
              #  ax.fill_between(lags_xcorr/128, mean_xcorr-np.std(xcorr,axis=1),
               #                  mean_xcorr+np.std(xcorr,axis=1),
                #                 alpha=0.4)
              #  ax.axvline(np.array(lags_xcorr/128)[peak], ls='--', color='red',alpha=0.5)
                ax.scatter(np.array(lags_xcorr/128)[peak], mean_xcorr[peak], marker='*', color='red',zorder=2)
                
                for pk in peak:
                    if (mean_xcorr[pk] >= upper[pk]) or (mean_xcorr[pk] <= lower[pk]):
                        ax.axvline(np.array(lags_xcorr/128)[pk], color='black', 
                                   zorder=1, alpha=0.5, linestyle='--', lw=1)
                
                ax.set_xlabel('Lag (s)')
                ax.set_ylabel('Cross-correlation')
               # ax.set_title(f'{band} band, {model.split("_")[-1]} by {model.split("_")[-2]}, {parcel.split("_")[1]}\npeak corr. time: {np.round(np.array(lags_xcorr/128)[peak]*1000,2)}ms')
                plt.tight_layout()
                sns.despine()
                fig.savefig(f'{FIG_PATH}/{band}-{model}-{parcel}-crosscorrelation.svg')
                
                #%%
                # now we roll all of them by the peak(s) that are above 95%
                if isinstance(peak, int):
                    peak = [peak]
                
                sign_peaks = [p for p in peak if mean_xcorr[p] >= upper[p]]
                
                if len(sign_peaks) != 0:
            
                    for pk in sign_peaks:
                        print(pk)
                        rolled_low = np.zeros(np.shape(low)[0])
                        
                        pearsons = []
                        rand_pearsons = []
                        for pp,_ in enumerate(subs):
                            rolled_low = np.roll(low[pp,:], lags_xcorr[pk], axis=0)
                            pearson = scipy.stats.pearsonr(rolled_low, high[pp,:])
                            pearsons.append(pearson.statistic)
                           
                            rand_pearson_list = []
                            # also roll the random ones
                            for randi in range(100):
                                rand_low = np.roll(trf_rand_list[pp][split_fts[1]][randi], lags_xcorr[pk], axis=0)
                                rand_pearson = scipy.stats.pearsonr(rand_low,trf_rand_list[pp][split_fts[0]][randi])
                                rand_pearson_list.append(rand_pearson.statistic)
                                                 
                            rand_pearsons.append(np.array(rand_pearson_list))
                        
                        meancorr = np.mean(pearsons)
                        rand_meancorr = np.mean(np.array(rand_pearsons), axis=0)
                        
                        fig,ax=plt.subplots(figsize=(3,4))
                        kde = sns.kdeplot(rand_meancorr, ax=ax, color='skyblue', label='_nolegend_')
                        
                        # Get the x and y data from the plotted line
                        x, y = kde.lines[0].get_data()
                        
                        # compute 5th and 95th percentiles
                        p5, p95 = np.percentile(rand_meancorr, [2.5, 97.5])
                        
                        # create mask
                        mask = (x >= p5) & (x <= p95)
                        
                        # Fill the area between the curve and the x-axis
                        ax.fill_between(x[mask], y[mask], color="skyblue", alpha=0.4)       
                        ax.axvline(meancorr, color='red', ls='--')
                        
                        wrdft = split_fts[-1].split("_")[-1]
                        synft = split_fts[-1].split("_")[0]
                        
                        ax.set_xlabel("Pearson's R")
                        ax.set_title(f'Low-{wrdft} {synft}\nrolled by {np.round((lags_xcorr[pk]/128)*1000, 1)}ms')
                        
                        ax.legend(['95% of random TRFs' ,'observed correlation'], frameon=False,loc='upper left')
                        
                        sns.despine()
                        plt.tight_layout()
                        
                        fig.savefig(f'{FIG_PATH}/{band}-{model}-{parcel}-crosscorrelation-roll-lag{lags_xcorr[pk]}.svg')
                
#%% let's add roll
band = 'delta'
model = 'split_distributional_bottomup_surprisal_topdown'
parcel = 'L_STSda_ROI-lh'

rolled_low = np.zeros(np.shape(low_channels))

for ch in list(range(np.shape(low_channels)[0])):
    rolled_low[ch,:] = np.roll(low_channels[ch,:], mode(peaks), axis=0) # peaks[ch]

pearson = np.diag(np.corrcoef(rolled_low, high_channels), k=len(ch_idx))

#%%

    #%%
#### you were here ####
peak, xcorr, mean_xcorr, lags_xcorr = crosscorrelate_split_trfs(high, low)
        
# visualize it
fig,ax=plt.subplots(figsize=(4,3))
ax.margins(x=0)
ax.plot(lags_xcorr/128,mean_xcorr)
ax.fill_between(lags_xcorr/128, mean_xcorr-np.std(xcorr,axis=0),
                 mean_xcorr+np.std(xcorr,axis=0),
                 alpha=0.4)
ax.axvline(np.array(lags_xcorr/128)[peak], ls='--', color='red',alpha=0.5)
ax.scatter(np.array(lags_xcorr/128)[peak], mean_xcorr[peak], marker='*', color='red',zorder=2)
ax.set_xlabel('Lag (s)')
ax.set_ylabel('Cross-correlation')
ax.set_title(f'{band} band, {model.split("_")[-1]} by {model.split("_")[-2]}, {parcel.split("_")[1]}\npeak corr. time: {np.round(np.array(lags_xcorr/128)[peak]*1000,2)}ms')
plt.tight_layout()
sns.despine()

# %%    

# load the TRFs
band = 'delta'
model = 'split_distributional_bottomup_surprisal_topdown'
parcel = 'L_STSda_ROI-lh'
iterations = 100 # to start

# let's automate this
for parcel in ['L_STSda_ROI-lh', 'L_STGa_ROI-lh', 'L_A5_ROI-lh']:

    # TEMPORARY
    # load the R2-values - this csv gives info about the relevant subjects
    df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-None-R2.csv')
    
    # TEMPORARY
    parcel_rvals = df_rvals[df_rvals['label'] == parcel]
    subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
    
    # get the split features present in the model
    split_fts = FEATURES_SPLIT[model][-2:]
            
    lbl = next(lbl for lbl in labels if lbl.name == parcel)
    
    # get the trfs
    delta_stsda = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
        subject, band, model, lbl, surface_infos[subject],
        source_spaces[subject], transes[subject], morphs[subject],
        src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=False)
        for subject in subs)
    
    # perform the cross-correlation
    high = np.array([trf['topdown_high_surprisal'] for trf in delta_stsda])
    low = np.array([trf['topdown_low_surprisal'] for trf in delta_stsda])
    
    peak, xcorr, mean_xcorr, lags_xcorr = crosscorrelate_split_trfs(high, low)
            
    # visualize it
    fig,ax=plt.subplots(figsize=(4,3))
    ax.margins(x=0)
    ax.plot(lags_xcorr/128,mean_xcorr)
    ax.fill_between(lags_xcorr/128, mean_xcorr-np.std(xcorr,axis=1),
                     mean_xcorr+np.std(xcorr,axis=1),
                     alpha=0.4)
    ax.axvline(np.array(lags_xcorr/128)[peak], ls='--', color='red',alpha=0.5)
    ax.scatter(np.array(lags_xcorr/128)[peak], mean_xcorr[peak], marker='*', color='red',zorder=2)
    ax.set_xlabel('Lag (s)')
    ax.set_ylabel('Cross-correlation')
    ax.set_title(f'Topdown low/high surprisal, delta band, {parcel.split("_")[1]}\npeak corr. time: {np.round(np.array(lags_xcorr/128)[peak],2)}s')
    plt.tight_layout()
    sns.despine()
    
    # cross-correlate the random splits too
    # load the random trfs
    trf_rand_list = []
    for subject in subs:
        trf_rand_list.append(extract_label_trf(subject, band, model, lbl, surface_infos[subject],
                                     source_spaces[subject], transes[subject], morphs[subject],
                                     src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=True))
     
    # and do this randomly
    rand_results = Parallel(n_jobs=-1, prefer='threads')(delayed(crosscorrelate_split_trfs)(
        [trf_rand_list[subix][split_fts[0]][randi] for subix in range(len(subs))],
        [trf_rand_list[subix][split_fts[1]][randi] for subix in range(len(subs))],axis=0)
        for randi in range(100))
    
    
    
    
# %% find the peak of the grand average




    
# %%
# A5, bottomup by surprisal