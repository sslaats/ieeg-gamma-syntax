# -*- coding: utf-8 -*-
"""
Created on Wed Apr  2 11:27:55 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import mne

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from sklearn import linear_model    
import scipy.stats as stats

# %% open files
band = 'delta' # 'gamma' #
trfdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/delta-split' #'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/lambda-error' #
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/'
subjects_dir = 'C:/Users/slaats/Documents/data/ds003688/derivatives/freesurfer/subjects'
plot_extremes = True
#bads = np.load(f'{resultsdir}/bads.npy')
#bads = np.concatenate([bads, np.array(['sub-09'])])


# %% examine r-values for all participants
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')]


#%% load the TRF

# gamma ft
FEATURES = {'bottomup_split_surprisal':['envelope', 'onset', 'wf', 'surprisal', 'bottomup_low_surprisal', 'bottomup_high_surprisal'],
            'bottomup_split_random':['envelope', 'onset', 'wf', 'surprisal', 'bottomup_low_random', 'bottomup_high_random']}

model = 'bottomup_split_surprisal'

# %%
# delta ft
FEATURES = {'bottomup_split_surprisal':['envelope', 'onset', 'wf', 'surprisal', 'topdown', 'bottomup_low_surprisal', 'bottomup_high_surprisal'],
            'bottomup_split_random':['envelope', 'onset', 'wf', 'surprisal', 'topdown', 'bottomup_low_random', 'bottomup_high_random'],
            'topdown_split_surprisal': ['envelope', 'onset', 'wf', 'surprisal', 'bottomup', 'topdown_low_surprisal', 'topdown_high_surprisal'],
            'topdown_split_random': ['envelope', 'onset', 'wf', 'surprisal', 'bottomup', 'topdown_low_random', 'topdown_high_random']}

model = 'bottomup_split_surprisal'


# %% plot all
# loop
label_trfs = {feature:[]  for feature in FEATURES[model]}

for subject in suitable.participant_id:
    
  #  label_trfs[subject] = {}
    
    if subject == 'sub-09':
        continue
    
    ppdir = f'{resultsdir}/{subject}'
    fname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-TRF.pkl'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    try:
        with open(fname, 'rb') as f:
            TRF_model = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: {model} in {band} band does not exist')
        continue
        
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif',
                                     verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    # test smaller labels
    labels = mne.read_labels_from_annot(subject,
                                        parc='aparc',
                                        hemi='lh',
                                        subjects_dir=subjects_dir,
                                        verbose=False)
           
        
    #  loop over the features 
    #fig,ax = plt.subplots(ncols=len(FEATURES[model]), figsize=(len(FEATURES[model])*3,3))
    
    for ifx, feature in enumerate(FEATURES[model]):
        # normalize all by the mean standard deviation 
        # to get rid of the effect of regularization
        # (we assume that the response should have the same
        # size across participants)
        ft = TRF_model[feature]
        
        ft_sd = np.mean(np.std(ft._data, axis=1))
        
        ft_nm = ft.copy()
        #ft_nm._data = ft._data / ft_sd
        
        # map into source space
        stc = mne.stc_near_sensors(ft_nm,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        
        """
        brain = mne.viz.plot_source_estimates(stc,
                                              subject,
                                              surface='white',
                                              colormap='coolwarm',
                                              colorbar=True,
                                              background='white',
                                              smoothing_steps=1,
                                              cortex='bone',
                                              )
        
        """
        # apply parcellation
        # which one?
        # Destrieux is smaller 2009a, may not be possible
        # then Desikan Kiliany - let's start with that one as a rough indic
               
        # extract timecourse using PCA
        ltc = mne.extract_label_time_course(stc, labels, src=src,
                                            mode='pca_flip',
                                            allow_empty=True,
                                            verbose=False)
        
        
        label_trfs[feature].append(ltc)
        
        colors = sns.color_palette('flare', n_colors=len(labels))
        
        # let's view them...
      #  for ix,label in enumerate(labels):
       #     ax[ifx].plot(ltc[ix,:], color=colors[ix])
        #    ax[ifx].set_title(feature)
        
  #  sns.despine()
   # ax[ifx].legend([l.name for l in labels], frameon=False)
   # plt.suptitle(subject)
   # plt.tight_layout()
        
#%% loop over the parcels
subject_colors = sns.color_palette('Spectral', n_colors=len(label_trfs['envelope']))

for feature in ['bottomup_low_surprisal', 'bottomup_high_surprisal']:#FEATURES[model]:

    for lix,label in enumerate(labels):
        
        fig,ax=plt.subplots(figsize=(6,4))
    
        for six, subject in enumerate(label_trfs[feature]):
            
            ltc = label_trfs[feature][six][lix]
            
            if all(ltc == 0):
                continue
            
            else:
                ax.plot(ltc, color=subject_colors[six])
                
        ax.set_title(f'{feature}: {label.name}')
        plt.tight_layout()
        sns.despine()
            
            
# %% cluster-based permutation test between high- and low surprisal
#colors = sns.color_palette('summer', n_colors=len(labels))
statfun = lambda x, y: mne.stats.cluster_level.ttest_1samp_no_p(x-y)

for lix,label in enumerate(labels):
    
    ltcs = []
    htcs = []
    nsub = 0
    
    for six,subject in enumerate(label_trfs[feature]):
        ltc = label_trfs['bottomup_low_surprisal'][six][lix]
        htc = label_trfs['bottomup_high_surprisal'][six][lix]
        
        if all(ltc == 0):
            # this means the subject had no electrodes in this parcel
            # ref. allow_empty=True
            continue
        
        else:
            nsub += 1
            ltcs.append(ltc)
            htcs.append(htc)
            
    if nsub == 0:
        print(f'\n{feature}, {band}, {label}: no subjects\n')
        continue
    
    ltcs = np.asarray(ltcs)
    htcs = np.asarray(htcs)
    
    p_threshold = 0.05
    df = nsub - 1  # degrees of freedom for the test
    t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)
    
    T, clusters, pvals, H0 = mne.stats.spatio_temporal_cluster_test([htcs, ltcs],
                                                         threshold=t_threshold,
                                                         stat_fun=statfun,
                                                         verbose='critical')
    
    if len(clusters) > 0:
        print(f'{feature}, {label.name}, {len(clusters)}, {pvals}')
        
    if any(pvals <= 0.1):
        
        sign_pvals = np.where(pvals <= 0.1)[0]
        
        if len(sign_pvals) > 1:
            # flatten the clusters
            sign_times = []
            for pix in sign_pvals:
                sign_times.append(clusters[pix][0])
            sign_times = np.concatenate(sign_times)
            
        else:
            sign_times = clusters[sign_pvals[0]][0]
            
        fig,ax=plt.subplots(figsize=(6,4))
        ax.set_xmargin(0)
        #ax.set_ylim(bottom=-0.001, top=0.001)
        
        ltc_mean = np.mean(ltcs, axis=0)
        ltc_std = np.std(ltcs, axis=0)
        
        htc_mean = np.mean(htcs, axis=0)
        htc_std = np.std(htcs, axis=0)
        
        ax.plot(TRF_model.times, ltc_mean, color='cornflowerblue', lw=2, ls='--')
        ax.fill_between(TRF_model.times, y1=ltc_mean-ltc_std, y2=ltc_mean+ltc_std, alpha=0.5, color='cornflowerblue')
        
        ax.plot(TRF_model.times, htc_mean, color='tomato', lw=2, ls='-')
        ax.fill_between(TRF_model.times, y1=htc_mean-htc_std, y2=htc_mean+htc_std, alpha=0.5, color='tomato')
                
        ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
        
        sign_filter = np.zeros((len(TRF_model.times)))
        sign_filter[:] = np.nan
        sign_filter[sign_times] = 1
                    
        ax.plot(TRF_model.times, sign_filter*0+0.02,
                transform=ax.get_xaxis_transform(), color='k', lw=4)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Coef. (a.u.)')
        
        ax.set_title(f'{"".join([band[0].upper(), band[1:]])} band: Surprisal effect on bottom-up in {label.name[:-3]} (N = {nsub})')
        sns.despine()
        plt.tight_layout()
        
      #  fig.savefig(f'{trfdir}/trf-{band}-bottomup-by-surprisal-{label.name[:-3]}-cluster-result.svg')

# %% USE HTP PPM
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
    
label_trfs = {feature:[]  for feature in FEATURES[model]}

for subject in suitable.participant_id:
    
  #  label_trfs[subject] = {}
    
    if subject == 'sub-09':
        continue
    
    ppdir = f'{resultsdir}/{subject}'
    fname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-TRF.pkl'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    try:
        with open(fname, 'rb') as f:
            TRF_model = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: {model} in {band} band does not exist')
        continue
        
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif',
                                     verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
                 
    #  loop over the features 
    #fig,ax = plt.subplots(ncols=len(FEATURES[model]), figsize=(len(FEATURES[model])*3,3))
    
    for ifx, feature in enumerate(FEATURES[model]):
        # normalize all by the mean standard deviation 
        # to get rid of the effect of regularization
        # (we assume that the response should have the same
        # size across participants)
        ft = TRF_model[feature]
        
        #ft_sd = np.mean(np.std(ft._data, axis=1))
        
        ft_nm = ft.copy()
        #ft_nm._data = ft._data / ft_sd
        
        # map into source space
        stc = mne.stc_near_sensors(ft_nm,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        

        # MORPH
        morph = mne.compute_source_morph(src=src,
                                         subject_from=subject,
                                         subject_to='fsaverage',
                                         src_to=src_to,
                                         subjects_dir=subjects_dir,
                                         verbose=False)
        
        stc = morph.apply(stc)
                       
        # extract timecourse using PCA
        ltc = mne.extract_label_time_course(stc, labels, src=src_to,
                                            mode='pca_flip',
                                            allow_empty=True,
                                            verbose=False)
        
        
        label_trfs[feature].append(ltc)
                    
# %% cluster-based permutation test between high- and low surprisal
#colors = sns.color_palette('summer', n_colors=len(labels))
statfun = lambda x, y: mne.stats.cluster_level.ttest_1samp_no_p(x-y)

if model == 'topdown_split_surprisal':
    ft = 'topdown'
elif model == 'bottomup_split_surprisal':
    ft = 'bottomup'

for lix,label in enumerate(labels):
    
    ltcs = []
    htcs = []
    nsub = 0
    
    for six,subject in enumerate(label_trfs[feature]):
        ltc = label_trfs[f'{ft}_low_surprisal'][six][lix]
        htc = label_trfs[f'{ft}_high_surprisal'][six][lix]
        
        if all(ltc == 0):
            # this means the subject had no electrodes in this parcel
            # ref. allow_empty=True
            continue
        
        else:
            nsub += 1
            ltcs.append(ltc)
            htcs.append(htc)
            
    if nsub == 0:
        print(f'\n{feature}, {band}, {label}: no subjects\n')
        continue
    
    ltcs = np.asarray(ltcs)
    htcs = np.asarray(htcs)
    
    p_threshold = 0.05
    df = nsub - 1  # degrees of freedom for the test
    t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)
    
    T, clusters, pvals, H0 = mne.stats.spatio_temporal_cluster_test([htcs, ltcs],
                                                         threshold=t_threshold,
                                                         stat_fun=statfun,
                                                         verbose='critical')
    
   # if len(clusters) > 0:
    #    print(f'{feature}, {label.name}, {len(clusters)}, {pvals}')
        
    if any(pvals <= 0.05):
        
        sign_pvals = np.where(pvals <= 0.05)[0]
        
        if len(sign_pvals) > 1:
            # flatten the clusters
            sign_times = []
            for pix in sign_pvals:
                sign_times.append(clusters[pix][0])
            sign_times = np.concatenate(sign_times)
            
        else:
            sign_times = clusters[sign_pvals[0]][0]
            
        fig,ax=plt.subplots(figsize=(6,4))
        ax.set_xmargin(0)
        #ax.set_ylim(bottom=-0.001, top=0.001)
        
        ltc_mean = np.mean(ltcs, axis=0)
        ltc_std = np.std(ltcs, axis=0)
        
        htc_mean = np.mean(htcs, axis=0)
        htc_std = np.std(htcs, axis=0)
        
        ax.plot(TRF_model.times, ltc_mean, color='cornflowerblue', lw=2, ls='--')
        ax.plot(TRF_model.times, htc_mean, color='tomato', lw=2)
        
        ax.legend(labels=['Low surprisal', 'High surprisal'], frameon=False)
        
        ax.fill_between(TRF_model.times, y1=ltc_mean-ltc_std, y2=ltc_mean+ltc_std, alpha=0.5, color='cornflowerblue')
        
        
        ax.fill_between(TRF_model.times, y1=htc_mean-htc_std, y2=htc_mean+htc_std, alpha=0.5, color='tomato')
                
        ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
        
        sign_filter = np.zeros((len(TRF_model.times)))
        sign_filter[:] = np.nan
        sign_filter[sign_times] = 1
                    
        ax.plot(TRF_model.times, sign_filter*0+0.02,
                transform=ax.get_xaxis_transform(), color='k', lw=4)
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Coef. (a.u.)')
        
        ax.set_title(f'{"".join([band[0].upper(), band[1:]])}: Surprisal effect on {ft} in {label.name[2:-7]} (N = {nsub})')
        sns.despine()
        plt.tight_layout()
        
        fig.savefig(f'{trfdir}/trf-{band}-bottomup-by-surprisal-{label.name[2:-7]}-cluster-result.svg')
            
# %%
from scipy.signal import correlate, correlation_lags, find_peaks

# really quickly correlate the means
lags_xcorr = correlation_lags(len(ltc_mean), len(htc_mean), 'same')
c = correlate(htc_mean, ltc_mean, mode='same') / (np.std(htc_mean)*np.std(ltc_mean)) / len(ltc_mean)


# %%

    
        
    
    fig = TRF_model.plot_all()  
    plt.suptitle(f'{subject}, {band} (lambda: {alpha}')
    fig.savefig(f'{resultsdir}/{subject}-TRF-{band}-{model}.png')













# extract label time-courses for stats [ORDER?]



# morph to fsaverage for visualization



# plot



