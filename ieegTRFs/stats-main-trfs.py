# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 16:31:20 2026

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.stats import lmer_permutation_test
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import _rgb
import mne
import statsmodels.formula.api as smf

from joblib import Parallel, delayed
import tqdm

import imageio.v3 as iio

import matplotlib.colors as mcolors

surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')


pd.options.mode.chained_assignment = None
#SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
import matplotlib.pyplot as plt

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
feature_trfs = {ft: [] for ft in feats}
feature_trfs_id = {ft: [] for ft in feats}

# %%
band = 'nelson-gamma'
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')

fig,axes = plt.subplots(nrows=4, figsize=(6,9),sharex=True,sharey=True)
for ft,ax in zip(feats,axes):
    ax.margins(x=0)
    ax.set_title(ft)
    

for subject in SUBJECTS:
    subdf = df_rvals.loc[df_rvals['subject']==subject]
    
    for electrode in subdf['ch_name'].unique():
        elecdf = subdf.loc[subdf['ch_name'] == electrode]
        
        # significant features
        signi_feats = elecdf.loc[(elecdf['coef']>0)&(elecdf['pvalue'] <= 0.05), 'feature'].values
        
        # get the model that has only the significant features
        model = [mdl for mdl,features in FEATURES.items() if sorted(features[3:]) == sorted(signi_feats)][0]
        
        trf = load_trf(subject, band, model, is_random=False)
        
        for feature in elecdf['feature'].unique():
            
            ix = feats.index(feature)
                        
            if (elecdf.loc[elecdf['feature'] == feature, 'coef'].values > 0)&(elecdf.loc[elecdf['feature'] == feature, 'pvalue'].values <= 0.05):
                    
                    # get this feature
                    try:
                        evok = trf[feature]
                    except KeyError:
                        print(f'{feature} not present in best model {best_model} for sensor {electrode} of subject {subject}')
                        print(elecdf.loc[elecdf['feature'] == feature, 'coef'].values)
                        
                    ch_trf = evok.copy().pick([electrode])
                    feature_trfs[feature].append(ch_trf)
                    feature_trfs_id[feature].append((subject, electrode, ch_trf))
                    
                    x,y,z = ch_trf.info['chs'][0]['loc'][:3]
                    axes[ix].plot(ch_trf.times, ch_trf.data[0,:], color=_rgb(x,y,z), lw=1, alpha=0.4)


# %% let us look 
                    
# %% PCA per feature -- this is not very informative
from sklearn.decomposition import PCA
from scipy.stats import zscore
import seaborn as sns

N = 5

fig,axes=plt.subplots(nrows=4,ncols=3, figsize=(9,6))

feature_components = {ft: [] for ft in feats}
locs = []

for i, (ft, trfs) in enumerate(feature_trfs.items()):
    print(ft)
    axes[i,0].margins(x=0)
    axes[i,1].margins(x=0)
    
    for trf in trfs:
        x,y,z = trf.info['chs'][0]['loc'][:3]
        
        locs.append((trf.info['chs'][0]['ch_name'], (x,y,z)))
        axes[i,0].plot(trf.times, trf.data[0,:], color=_rgb(x,y,z), lw=1, alpha=0.4)

    dt = np.squeeze(np.array([tr._data for tr in trfs])).T
    ch_names = [tr.ch_names[0] for tr in trfs]
    
    # normalize data to have a mean of 0 and a variance of 1
    dtz = zscore(dt, axis=0)
  #  plt.plot(dtz)
    
   # print(dt.shape)

    pca = PCA(n_components=N)
    
    pca.fit(dtz)
    loadings = pca.components_
    
    # get the top 10% channels that contribute most to each component
    top_n = int(np.round(0.1 * dtz.shape[1]))
    for component in range(N):
        
        idx_sorted = np.argsort(np.abs(loadings[component]))[::-1][:top_n]
        top = [(ch_names[i], loadings[component,i]) for i in idx_sorted]
        feature_components[ft].append((component,top))
      #  print(component, top)
    
    
    scores = pca.score_samples(dtz)
    mscore = np.mean(scores)
    #print(mscore)
            
    H = pca.fit_transform(dtz)
       # print(H.shape)
    
    axes[i,1].plot(trf.times,H)
    axes[i,2].plot(trf.times,scores)

plt.tight_layout()
sns.despine()

# %% Nelson-like plots for average coefficients between 200 and 500 milliseconds post word nset
# better to do for multiple time-windows
# steps: get the average values and the sensor locations
feature_coefs = {ft: [] for ft in feats}
all_coefs = []

for i, (ft, trfs) in enumerate(feature_trfs.items()):
    
    for trf in trfs:
        
        cropped = trf.copy().crop(tmin=0.2, tmax=0.5)
        mean = np.mean(cropped._data)
        all_coefs.append(mean)
        
        # get the vertex
        subject = trf.info['subject_info']['his_id']
        ch_name = trf.info['ch_names'][0]
        
        electrodes = electrode_positions[subject]
        
        coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] 
        feature_coefs[ft].append((coord,mean))

vmin = np.min(all_coefs)
vmax = np.max(all_coefs)

if vmax >= abs(vlim):
    vlim = vmax
else: 
    vlim = abs(vmin)
    
# overruling the vlim
vlim = 0.002

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

# create frame
fig,axes=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])

for ax,ft in zip(axes,feats):
    
   res = feature_coefs[ft]
    
    # visualization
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
       title=ft,
       silhouette=True)

   brain.add_annotation('aparc', borders=True, color='white')
   
   for coord,val in res:
       color = colordict[val]
       brain.add_foci(coord, hemi='lh',
                      color=color,
                      alpha=1,
                      scale_factor=0.7,
                      coords_as_verts=True)
       
    
   
   brain.show_view(row=1, elevation=130)
   img=brain.screenshot()
   brain.close()
   
   ax.imshow(img)
   ax.set_axis_off()
   ax.set_title(ft)
   
# plot colorbar
plt.colorbar(sm, cax=axes[-1], label='mean coef. (200-500ms)', shrink=0.5)
plt.tight_layout()

    
#%% timeline of the coefficients
# steps: get the average values and the sensor locations
feature_coefs_windows = {ft: [] for ft in feats}
all_coefs = []

windows = [(-0.1, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
          (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]

#wrange = np.linspace(-0.1, 1, 23)
#windows = [(n, wrange[i+1]) for i,n in enumerate(wrange[:-1])]

tmp_copy_trfs = feature_trfs.copy()

for i, (ft, trfs) in enumerate(tmp_copy_trfs.items()):
    
    for trf in trfs:
        
        tmp = trf.copy()
        
        tmp_coefs = []
        # get the vertex
        subject = trf.info['subject_info']['his_id']
        ch_name = trf.info['ch_names'][0]
        
        electrodes = electrode_positions[subject]
        coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] 
   
        for window in windows:
            print(window)
            
            cropped = tmp.copy().crop(tmin=window[0], tmax=window[1])
            mean = np.mean(cropped._data)
            tmp_coefs.append(mean)
            all_coefs.append(mean)
         
        feature_coefs_windows[ft].append((coord,tmp_coefs))
        
        
#%% separate pictures
# overruling the vlim
vlim = 0.002

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

for ft in reversed(feats):
    
     # visualization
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
       title=ft,
       silhouette=True)

    brain.add_annotation('aparc', borders=True, color='white')
    res = feature_coefs_windows[ft]
    
    for ix,window in enumerate(windows):
                
        fig,ax = plt.subplots(ncols=2, figsize=(4,6), width_ratios=[1,0.05])
   
        for coord,vals in res:
           
            color = colordict[vals[ix]]
            brain.add_foci(coord, hemi='lh',
                           color=color,
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)

        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        

        ax[0].imshow(img)
        ax[0].set_axis_off()
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[-1], label=f'mean coef.', shrink=0.5)
        plt.suptitle(f'{ft}\n{int(window[0]*1000)}-{int(window[1]*1000)}ms')
        plt.tight_layout()
    
        fig.savefig(f'{FIG_PATH}/{band}-{ft}-timecourse-coefficients-{window}.svg')
        
    brain.close()

#%%
vmin = np.min(all_coefs)
vmax = np.max(all_coefs)

if vmax >= abs(vmin):
    vlim = vmax
else: 
    vlim = abs(vmin)
    
# overruling the vlim
vlim = 0.002

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

for ft in feats:
    
    fig,axes = plt.subplots(ncols=12, figsize=(25,5),
                            width_ratios=[1,1,1,1,1,1,1,1,1,1,1,0.05])
    
    res = feature_coefs_windows[ft]
    
    # visualization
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
       title=ft,
       silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
       
    for ix,window in enumerate(windows):
                

        for coord,vals in res:
           
            color = colordict[vals[ix]]
            brain.add_foci(coord, hemi='lh',
                           color=color,
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)

        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        
        axes[ix].imshow(img)
        axes[ix].set_axis_off()
        axes[ix].set_title(f'{'-'.join([str(int(i*1000)) for i in window])} ms')

    brain.close()
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label=f'mean coef.', shrink=0.5)
    plt.suptitle(ft, fontsize='x-large')
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-{ft}-timecourse-coefficients.svg')
    
# %% let's see if the important stuff is still visible with a 200ms window
# steps: get the average values and the sensor locations
feature_coefs_windows = {ft: [] for ft in feats}
all_coefs = []

windows = [(-0.1, 0.0), (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]

#wrange = np.linspace(-0.1, 1, 23)
#windows = [(n, wrange[i+1]) for i,n in enumerate(wrange[:-1])]

tmp_copy_trfs = feature_trfs.copy()

for i, (ft, trfs) in enumerate(tmp_copy_trfs.items()):
    
    for trf in trfs:
        
        tmp = trf.copy()
        
        tmp_coefs = []
        # get the vertex
        subject = trf.info['subject_info']['his_id']
        ch_name = trf.info['ch_names'][0]
        
        electrodes = electrode_positions[subject]
        coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] 
   
        for window in windows:
            print(window)
            
            cropped = tmp.copy().crop(tmin=window[0], tmax=window[1])
            mean = np.mean(cropped._data)
            tmp_coefs.append(mean)
            all_coefs.append(mean)
         
        feature_coefs_windows[ft].append((coord,tmp_coefs))
        
# overruling the vlim
vlim = 0.002

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

for ft in feats:
    
    fig,axes = plt.subplots(ncols=7, figsize=(15,5),
                            width_ratios=[1,1,1,1,1,1,0.05])
    
    res = feature_coefs_windows[ft]
    
    # visualization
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
       title=ft,
       silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
       
    for ix,window in enumerate(windows):
                

        for coord,vals in res:
           
            color = colordict[vals[ix]]
            brain.add_foci(coord, hemi='lh',
                           color=color,
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)

        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        
        axes[ix].imshow(img)
        axes[ix].set_axis_off()
        axes[ix].set_title(f'{'-'.join([str(int(i*1000)) for i in window])} ms')

    brain.close()
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label=f'mean coef.', shrink=0.5)
    plt.suptitle(ft, fontsize='x-large')
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-{ft}-timecourse-coefficients-200ms.svg')
        
    
# %% make a video
vmin = np.min(all_coefs)
vmax = np.max(all_coefs)

if vmax >= abs(vmin):
    vlim = vmax
else: 
    vlim = abs(vmin)
    
# overruling the vlim
vlim = 0.002

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

for ft in feats:
    
   # if os.path.isfile(f'{FIG_PATH}/trf-hgp-{ft}-avg.mp4'):
    #    continue
    
    imgs = []
    
     # visualization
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
       title=ft,
       silhouette=True)

    brain.add_annotation('aparc', borders=True, color='white')  
    res = feature_coefs_windows[ft]
    
    for ix,window in enumerate(windows):          

        for coord,vals in res:
           
            color = colordict[vals[ix]]
            brain.add_foci(coord, hemi='lh',
                           color=color,
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)

        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        imgs.append(img)
    
    brain.close()      
    iio.imwrite(f'{FIG_PATH}/trf-hgp-{ft}-avg.mp4', imgs, fps=5)

        
# %% make a video, let's start with bottom-up
# first, we get coordinates for every trf/time-point
vlim = 0.002

smooth = True

# temporal smoothing window with a std of 50 milliseconds
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

times = feature_trfs['surprisal'][0].times

for ft in reversed(feats):
    if smooth:
        allcoefs = list(np.squeeze(np.hstack([np.apply_along_axis(np.convolve, 1, trf.data, win, 'same') for trf in feature_trfs[ft]])))
    else:
        allcoefs = list(np.squeeze(np.hstack([trf.data for trf in feature_trfs[ft]])))
    
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)
    
    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map coefficients onto the colormap
    values_for_cmap = allcoefs.copy()
    values_for_cmap.sort()
    
    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)
    
    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    if smooth:
        large_trf = np.vstack([np.apply_along_axis(np.convolve, 1, trf.data, win, 'same') for trf in feature_trfs[ft]])
    else:
        large_trf = np.vstack([trf.data for trf in feature_trfs[ft]]) # sensors, time-points
    
    coordinates = []
    for trf in feature_trfs[ft]:
        
        # get the vertex
        subject = trf.info['subject_info']['his_id']
        ch_name = trf.info['ch_names'][0]
        
        electrodes = electrode_positions[subject]
        coordinates.append(electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0])
    
     # visualization
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(400, 800),
        title=ft,
        silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
    
    imgs = []
    
    # loop over the time points
    for t in range(140):
        
        for coord,value in zip(coordinates, large_trf[:,t]):
            
            brain.add_foci(coords=coord,
                           color = colordict[value],
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)
            
        brain.show_view(row=1, elevation=130)
        brain.add_text(0.35,0.9,f't = {np.round(times[t], 3)} s')
        img = brain.screenshot()
        imgs.append(img)
        
        brain.remove_text()
        
    brain.close()
    iio.imwrite(f'{FIG_PATH}/trf-hgp-{ft}-smooth.mp4', imgs, fps=10)
    
# %%

 # visualization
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
    title=ft,
    silhouette=True)
 
brain.add_foci(coords=[r[0] for r in res[:10]], hemi='lh', color=colors[0],
               coords_as_verts=True)

brain.add_foci(coords=[r[0] for r in res[:10]], hemi='lh', color=colors[1000],
               coords_as_verts=True)


# %% read the svg images and turn them into a gif
import imageio as io

for ft in feats:
    
    imgs = []
    for window in windows:
        
        fname = f'{FIG_PATH}/{ft}-timecourse-coefficients-{window}.svg'
        im = io.imread(fname, format='svg')
        
        imgs.append(im)
    
    iio.imwrite(f'{FIG_PATH}/trf-hgp-{ft}-100msavgs.mp4', imgs, duration=10)
    
# %% plot the time-courses per label
parcellation = 'aparc'#'aparc.a2009s'

electrode_labels = [pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-ch-to-{parcellation}.csv') for subject in SUBJECTS]

# change this to a dataframe
labeldf = pd.concat(electrode_labels)
labeldf = labeldf.rename(columns={'Unnamed: 0': 'ch_idx'})

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
electrode_positions_list = []
for subject,elec_df in electrode_positions.items():
    elec_df['subject'] = [subject]*len(elec_df)
    electrode_positions_list.append(elec_df)

positions = pd.concat(electrode_positions_list)

src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')
locs = src[0]['rr'][positions['vert'].values]
positions[['x', 'y', 'z']] = locs
x,y,z=locs.T
colors = _rgb(x,y,z)
positions[['R', 'G', 'B']] = colors

# let's get the labels
labs = []
for ix,posit in positions.iterrows():
    
    lab = labeldf.loc[(labeldf['subject'] == posit['subject'])&(labeldf['ch_name'] == posit['ch_name']), 'label_name'].values
    if len(lab) > 0:
        lab = lab[0]
    else:
        lab = 'NoLabel'
    labs.append(lab)
    
positions['label'] = labs

#%% waveforms per label for the labels estimated on the individual participant
import seaborn as sns

smooth = True
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

# loop over the labelnames
for label_name in labeldf['label_name'].unique():
    
    fig,axes=plt.subplots(figsize=(6,9), nrows=len(feats), sharex=True, sharey=False)
    label_info = labeldf.loc[labeldf['label_name'] == label_name]
    
    for feat_idx,feature in enumerate(feats):
        axes[feat_idx].margins(x=0)
        trfs = feature_trfs_id[feature]
        trf_collect = []
        
        for trf_info in trfs:
            
            subject = trf_info[0]
            ch_name = trf_info[1]
            trf_wave = trf_info[2]
                     
            if subject in label_info['subject'].values and ch_name in label_info['ch_name'].values:

                c = positions.loc[(positions['subject']==subject)&(positions['ch_name']==ch_name), ['R', 'G', 'B']].values
                
                if smooth:
                    dt = np.squeeze(np.apply_along_axis(np.convolve, 1, trf_wave.data, win, 'same'))
                else:
                    dt = np.squeeze(trf_wave.data)
                
                # plot it!
                axes[feat_idx].plot(trf_wave.times,dt, color=c, lw=1, alpha=0.7)
                
                # to calculate mean
                trf_collect.append(dt)
                
        axes[feat_idx].set_title(feature)
        
        if len(trf_collect) > 1:
            axes[feat_idx].plot(trf_wave.times, np.mean(np.array(trf_collect),axis=0), color='black', lw=2)
    
    plt.suptitle(label_name)
    plt.tight_layout()
    sns.despine()
    
# %% waveforms per label for HCPMMP1
labels = mne.read_labels_from_annot('fsaverage', parc='HCPMMP1', hemi='lh', surf_name='pial')

# number of plots should be equal to number of labels
labelwaves = dict.fromkeys([l.name for l in labels])

for label in labels:
    trf_waves = {}
    colors = {}
    
    for feat_idx, feature in enumerate(feats):
        trf_waves[feature] = []
        colors[feature] = []
        
        axes[feat_idx].margins(x=0)
        trfs = feature_trfs_id[feature]
        trf_collect = []
        
        for subject,ch_name,trf_wave in trfs:
            
            # find the label?
            # get the vertex
            vert = positions.loc[(positions['subject'] == subject)&(positions['ch_name']==ch_name), 'vert'].values[0]
            
            # see if vertex in label
            if vert in label.vertices:
                
                # if yes, add the waveform and the color to a list
                c = positions.loc[(positions['subject']==subject)&(positions['ch_name']==ch_name), ['R', 'G', 'B']].values
                
                trf_waves[feature].append(trf_wave)
                colors[feature].append(c)
        
    # check if it's all empty
    n_waves = sum([len(c) for c in colors.values()])
    
    if n_waves == 0:
        continue
    
    else:
        labelwaves[label.name] = (trf_waves, colors)

#%%
from ieegTRFs.ieeg import see_label
smooth = True
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

emptylabels = []
for nr, (labelname,result) in enumerate(labelwaves.items()):
    
    if nr == 5:
        break

    if result is None:
        emptylabels.append(labelname)
        
    else:
        fig,axes=plt.subplots(figsize=(8,12), nrows=len(feats), ncols=2, width_ratios=[1,0.4])
        
        trfwav, color = result
        
        for feat_idx,feature in enumerate(feats):
            
            axes[feat_idx,0].margins(x=0)
            
            # create a brain
            fsavbrain = mne.viz.Brain(
                'fsaverage',
                "lh",
                "inflated",
                subjects_dir=subjects_dir,
                cortex='gainsboro', #"classic",
                alpha=1,
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 2000),
                title=feature,
                silhouette=True
            )
        
            fsavbrain.add_annotation('aparc', borders=True, color='white')
            
            trfs = trfwav[feature]
            cs = color[feature]
            
            for trf,c in zip(trfs,cs):
                
                subject = trf.info['subject_info']['his_id']
                chname = trf.info['ch_names'][0]
                vert = positions.loc[(positions['subject']==subject)&(positions['ch_name']==chname), 'vert'].values[0]
                                
                if smooth:
                    dt = np.squeeze(np.apply_along_axis(np.convolve, 1, trf.data, win, 'same'))
                else:
                    dt = np.squeeze(trf.data)
                
                # plot it!
                axes[feat_idx,0].plot(trf.times, dt, color=c, lw=1, alpha=1)
                
                fsavbrain.add_foci(vert, hemi='lh', 
                               color=c, alpha=1, 
                               scale_factor=0.8,
                               coords_as_verts=True
                               )
              
            axes[feat_idx,0].set_title(feature)
            
            # viz it
            fsavbrain.show_view(row=1, elevation=130, distance=300)
            fsavbrain.show_view(row=0, distance=300)
            img = fsavbrain.screenshot()
            fsavbrain.close()
            
            axes[feat_idx,1].imshow(img)
            axes[feat_idx,1].set_axis_off()

        plt.suptitle(labelname)
        plt.tight_layout()
        sns.despine()
        
        
        
        
# %% correlation matrix for signals per feature
sort = True
smooth = True
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

for feat_idx,feature in enumerate(feats):
    
    trfs_evoked = feature_trfs_id[feature]
    if smooth:
        trfs = [np.squeeze(np.apply_along_axis(np.convolve, 1, t[2].data, win, 'same')) for t in trfs_evoked]
    else:
        trfs = [np.squeeze(t[2].data) for t in trfs_evoked]
    subs = [t[0] for t in trfs_evoked]
    chs = [t[1] for t in trfs_evoked]
    
    labs = [positions.loc[(positions['subject'] == sub) & (positions['ch_name'] == ch), 'label'].values[0] for sub,ch in zip(subs,chs)]
    
    if sort:
        # sort them on the basis of labs
        labs,subs,chs,trfs = zip(*sorted(zip(labs,subs,chs,trfs)))
        
    # get the correlation matrix
    corr = np.corrcoef(np.vstack(trfs))
    
    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.set_theme(style='white')
    sns.set_context('talk')

    fig,ax = plt.subplots(nrows=1, figsize=(22,20))
    heat = sns.heatmap(corr, vmin=-1, vmax=1, center = 0,
                     cmap = sns.diverging_palette(220,20, n=200),
                     square=True,
                     annot=False,
                     ax=ax,
                     mask=mask,
                     linewidths=.5,
                     cbar=True,
                     cbar_kws={'shrink':.5})

    ticklabs = [f'{lab}' for lab,sub,ch in zip(labs,subs,chs)]
    plt.xticks(np.arange(len(ticklabs))+0.5, ticklabs, rotation=45)
    plt.yticks(np.arange(len(ticklabs))+0.5, ticklabs, rotation='horizontal')
    
 #   ax.set_xticklabels([f'{lab.values[0][0]} {ch}' for lab,ch in zip(labs,chs)])
    for item in heat.get_xticklabels():
        item.set_rotation(90)

    ax.set_title(f'{feature}\nCorrelation between sensor time-courses (unsmoothed)')
    
# %% for visualization: cluster all electrodes using distance (and maybe their distance to the PCA components?)
import matplotlib.pyplot as plt
#%matplotlib inline
from sklearn.cluster import DBSCAN

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

# all used vertices
used_verts = np.concatenate([elec['vert'].values for _,elec in electrode_positions.items()])
vert_ids = [(elec['vert'].values, [subj]*len(elec)) for subj,elec in electrode_positions.items()]
vertidx = np.array([list(src[0]['vertno']).index(v) for v in used_verts])
locs = src[0]['rr'][used_verts]
x,y,z = locs.T

# let's try to cluster them
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x,y,z, s=3)
ax.view_init(azim=200)
plt.show()

#%%
model = DBSCAN(eps=0.005, min_samples=2)
model.fit_predict(locs)
pred = model.fit_predict(locs)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(x,y,z, c=model.labels_, s=3)
ax.view_init(azim=200)
plt.show()

print("number of clusters found: {}".format(len(set(model.labels_))))
print('cluster for each point: ', model.labels_)

# number of electrodes per cluster
for cluster_i in range(len(set(model.labels_))):
    
    print(sum(model.labels_ == cluster_i))
