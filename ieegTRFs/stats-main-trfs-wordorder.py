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
feats = ['surprisal', 'entropy', 'bottomup', 'topdown', 'wordorder']
feature_trfs = {ft: [] for ft in feats}

combined_dict = FEATURES.copy()
for key,value in FEATURES_WO.items():
    combined_dict[key] = value

# %%
band = 'nelson-gamma'
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-wordorder-comparison.csv')

fig,axes = plt.subplots(nrows=5, figsize=(6,10),sharex=True,sharey=True)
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
        model = [mdl for mdl,features in combined_dict.items() if sorted(features[3:]) == sorted(signi_feats)][0]
        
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
                    
                    x,y,z = ch_trf.info['chs'][0]['loc'][:3]
                    axes[ix].plot(ch_trf.times, ch_trf.data[0,:], color=_rgb(x,y,z), lw=1, alpha=0.4)
   
                    
# %% PCA per feature -- this is not very informative
from sklearn.decomposition import PCA
from scipy.stats import zscore
import seaborn as sns

N = 5

fig,axes=plt.subplots(nrows=4,ncols=3, figsize=(9,6))

feature_components = {ft: [] for ft in feats}

for i, (ft, trfs) in enumerate(feature_trfs.items()):
    print(ft)
    axes[i,0].margins(x=0)
    axes[i,1].margins(x=0)
    
    for trf in trfs:
        x,y,z = trf.info['chs'][0]['loc'][:3]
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
        print(component, top)
    
    
    scores = pca.score_samples(dtz)
    mscore = np.mean(scores)
    print(mscore)
            
    H = pca.fit_transform(dtz)
       # print(H.shape)
    
    axes[i,1].plot(H)
    axes[i,2].plot(scores)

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

for ft in feats:
    
    fig,axes = plt.subplots(ncols=12, figsize=(40,6),
                            width_ratios=[1,1,1,1,1,1,1,1,1,1,1,0.05])
    
    res = feature_coefs_windows[ft]
    
    for ix,window in enumerate(windows):
                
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
   
        for coord,vals in res:
           
            color = colordict[vals[ix]]
            brain.add_foci(coord, hemi='lh',
                           color=color,
                           alpha=1,
                           scale_factor=0.7,
                           coords_as_verts=True)

        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()

        axes[ix].imshow(img)
        axes[ix].set_axis_off()
        axes[ix].set_title(window)

    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label=f'mean coef.', shrink=0.5)
    plt.suptitle(ft)
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-{ft}-timecourse-coefficients-wordorder.svg')
    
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
        
