# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 09:42:27 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
import dipy
import mne
import nilearn
import mne_bids
from scipy.spatial import cKDTree

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import seaborn as sns

from ieegTRFs.config import *
from ieegTRFs.ieeg import load_trf

save = True

# individual subject colors
colors = sns.color_palette('Spectral', len(SUBJECTS))

# surface info & source info
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-pial-src.fif', verbose=False) for subject in SUBJECTS}
src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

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


# %% first: let us do a general check of the reconstruction accuracies.
bands = ['delta', 'theta', 'nelson-gamma']
band_colors = {'delta': 'teal',
               'nelson-gamma': 'goldenrod',
               'theta': 'crimson'}

band_data = {band: pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv') for band in bands}

fig,ax=plt.subplots(figsize=(10,10),ncols=4,nrows=4)

for ix,model in enumerate(FEATURES.keys()):
    
    for band in bands:
        
        # load the R-values
        df_band = band_data[band]
        
        ax.flatten()[ix].hist(df_band.loc[df_band['model']==model,'rvalue'].values, bins=np.linspace(-0.025,0.08, num=100), color=band_colors[band],alpha=0.7)
        ax.flatten()[ix].set_title(model)
        
# %% individual electrode locations
for sub_idx, subject in enumerate(SUBJECTS):
        
    # load electrode positions
    method = 'spheres'
    electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-snap-electrode-coordinates-{method}.csv')   
    coords = electrodes[['x', 'y', 'z']]
    
    #ecog_chs = [ch for ch in surface_infos[subject]['chs']] # if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    #coords = np.array([ch['loc'][:3] for ch in ecog_chs]) * 1000
    
    # apply identity trans
    

    # visualize it for each participant
    brain = mne.viz.Brain(
        subject,
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex="classic",
        alpha=0.6,
        background="white",
        views=['lateral', 'medial'],
        size=(800, 1600),
        title=subject,
        silhouette=True
    )
    brain.add_foci(coords, hemi='lh', color='blue', scale_factor=0.3)
    brain.show_view(row=1,elevation=130)
    img = brain.screenshot()
    brain.close()

    fig,ax=plt.subplots(figsize=(6,8))
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f'{subject}',fontsize='xx-large')
    plt.tight_layout()
    fig.savefig(f'C:/users/slaats/Documents/project2-ieeg-gamma/electrode-positions/{subject}-electrodes-snapped-{method}.jpg')
   # fig.savefig(f'{FIG_PATH}/{subject}/{subject}-electrodes-{method}.svg')

# %% visualize the reconstruction accuracy for the smallest and largest model
# and their difference
title_dict = {'main_null': 'base model',
              'main_distributional_topdown_bottomup': 'full model',
              'difference': 'difference'}

for band in ['theta', 'delta', 'nelson-gamma',]: #'delta', 'theta'
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
    
    rmin = np.min(df_band['rvalue'])
    rmax = np.max(df_band['rvalue'])
    
   # print(band, rmin, rmax)
   # nelson-gamma -0.0128, 0.123224
   # delta -0.3188405, 0.222338
   # theta -0.015, 0.019
    
    vlim = 0.1
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['rvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    ### create a 'difference' model ####
    null = df_band.loc[df_band['model'] == 'main_null', 'rvalue'].values
    full = df_band.loc[df_band['model'] == 'main_distributional_topdown_bottomup', 'rvalue'].values
    
    difs = full-null
    
    difdf = df_band.loc[df_band['model'] == 'main_null'].copy()
    difdf['model'] = ['difference']*len(difdf)
    difdf['rvalue'] = difs
    
    df_band.head()
    difdf.head()
    
    df_band = pd.concat([df_band,difdf])
    
    difrmin = np.min(difdf['rvalue'])
    difrmax = np.max(difdf['rvalue'])
   # print(band, difrmin, difrmax)
   # theta -0.009169474710822802 0.0087994601231513
   # delta -0.023627472506109803 0.03223891420651376
   # nelson-gamma -0.003546771814695501 0.012063579004031405
   
    vlim = 0.02
    difnorm = mcolors.Normalize(vmin=-vlim, vmax=vlim)
    difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)
    difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
    difvalues_for_cmap.sort()

    # get colors corresponding to values
    difcolors = difsm.to_rgba(difvalues_for_cmap)

    # create a proper mapping
    difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}

    for subject in SUBJECTS:
        
        fig,ax=plt.subplots(ncols=5, figsize=(10,5), width_ratios=[1,1,0.04,1,0.04],
                            constrained_layout=True)        
        brain_axes = [ax[0], ax[1], ax[3]]
        for ix, model in enumerate(['main_null', 'main_distributional_topdown_bottomup', 'difference']):
            
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
            
            # visualization
            brain = mne.viz.Brain(
                subject,
                "lh",
                "pial",
                subjects_dir=subjects_dir,
                cortex="classic",
                alpha=0.8,
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 3200),
                title=subject,
                silhouette=True)
            
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
                
                if value[0] > 0:
                    scale = 0.7
                else:
                    scale = 0.4
                
                # get color
                if model == 'difference':
                    color=difcolordict[value[0]]
                    
                else:
                    color=colordict[value[0]]
                
                # get coordinate from surface_infos
                coord = [ch for ch in surface_infos[subject]['chs'] if ch['ch_name'] == ch_name][0]['loc'][:3]*1000
                            
                
                brain.add_foci(coord, hemi='lh', 
                               color=color, alpha=1, 
                               scale_factor=scale)
                        
            # viz it
            brain.show_view(row=1, elevation=130)
            img = brain.screenshot()
            brain.close()
            
            brain_axes[ix].imshow(img)
            brain_axes[ix].set_axis_off()
            brain_axes[ix].set_title(title_dict[model], fontdict={'fontsize': 'x-large'})
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[2], label='R$^{2}$-value', shrink=0.5)
        plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
             
        plt.suptitle(f'{subject} / {band}',fontdict={'fontsize': 'xx-large'})
        
        #plt.tight_layout()
            
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-raw-electrodes.svg')
            
        
# %% visualize the coefficients effects for each feature
for band in ['delta', 'theta', 'nelson-gamma']: #'nelson-gamma', 
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
    
    rmin = np.min(df_band['tvalue'])
    rmax = np.max(df_band['tvalue'])
    
  #  print(band, rmin, rmax)
   # nelson-gamma -49.541954069379685 31.085240717340557
   # delta -51.47733900770548 33.41955557162267
   # theta -52.26484266987435 28.76805429914996
    
  #  if abs(rmin) >= rmax:
   #     vlim = abs(rmin) - 5
   # else:
    #    vlim = rmax - 5
    
    vlim = 30
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['tvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    for subject in SUBJECTS:
        
        fig,ax=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
        
        for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]
            
            # visualization
            brain = mne.viz.Brain(
                subject,
                "lh",
                "pial",
                subjects_dir=subjects_dir,
                cortex="classic",
                alpha=1,
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 3200),
                title=subject,
                silhouette=True)
            
            for cix, ch_name in enumerate(surface_infos[subject]['ch_names']):
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
                
                # the sensors for which all the models are below zero need to go.
                if len(value) == 0:
                    # bad electrode
                    alpha = 0.8
                    scale = 0.3
                    color = np.array([0.0, 0.0, 0.0, 1.0])
                    
                else:

                    if df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0] <= 0.05:
                        alpha = 1
                        scale = 0.7
                        # get color
                        color=colordict[value[0]]
                    else:
                        alpha = 1
                        scale = 0.4
                        # get color
                        color=colordict[value[0]]
                    
                # get coordinate from surface_infos
                coord = [ch for ch in surface_infos[subject]['chs'] if ch['ch_name'] == ch_name][0]['loc'][:3]*1000
                                
                brain.add_foci(coord, hemi='lh', 
                               color=color, alpha=alpha, 
                               scale_factor=scale)
                        
            # viz it
            brain.show_view(row=1, elevation=130)
            img = brain.screenshot()
            brain.close()
            
            ax[ix].imshow(img)
            ax[ix].set_axis_off()
            ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
        plt.suptitle(f'{subject} / {band}')
        plt.tight_layout()
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-pcoef-electrodes.svg')
            

# %% visualize the effects for each feature on fsaverage using the csv file
for band in ['nelson-gamma', 'delta', 'theta']: #'nelson-gamma', 'delta', 'theta', 
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    rmin = np.min(df_band['tvalue'])
    rmax = np.max(df_band['tvalue'])
    
  #  print(band, rmin, rmax)
   # nelson-gamma -49.541954069379685 31.085240717340557
   # delta -51.47733900770548 33.41955557162267
   # theta -52.26484266987435 28.76805429914996    
    vlim = 30
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['tvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    fig,ax=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
    for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
        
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
            size=(1600, 3200),
            title=feature,
            silhouette=True
        )
    
        fsavbrain.add_annotation('aparc', borders=True, color='white')
        
        used_verts = []
        for subject in SUBJECTS:
            
            # load electrode positions
            electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv')
            
            # get the values for this subject
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]

            # loop over the channels
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
                pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
                
                if pval <= 0.05:
                    alpha=1
                    color=colordict[value[0]] # get color
                        
                    if value < 0:
                        scale = 0.6
                    else:

                        scale = 0.8 
                    
                else:
                    alpha = 1
                    scale = 0.2
                    color = 'black'
                
                if len(value) == 0:
                    # bad electrode
                    continue
                
                # get coordinate
                #coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']]
                coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] # get the one vertex
                
                # ensure all electrodes are visible
                if coord in used_verts:
                    if pval > 0.05:
                        continue # no need to plot an electrode that is already in use if no effect
                    
                    else:
                        coord += 1
                
                fsavbrain.add_foci(coord, hemi='lh', 
                               color=color, alpha=alpha, 
                               scale_factor=scale,
                               coords_as_verts=True
                               )
            
                used_verts.append(coord)
                
        # viz it
        fsavbrain.show_view(row=1, elevation=130)
        img = fsavbrain.screenshot()
        fsavbrain.close()
        
        ax[ix].imshow(img)
        ax[ix].set_axis_off()
        ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
        plt.suptitle(f'{band}')
        plt.tight_layout()
        
        if save: 
            fig.savefig(f'{FIG_PATH}/{band}-rvals-pcoef-electrodes.svg')

# %% visualize the reconstruction accuracy for the smallest and largest model
# and their difference
title_dict = {'main_null': 'base model',
              'main_distributional_topdown_bottomup': 'full model',
              'difference': 'difference'}

for band in ['theta', 'delta', 'nelson-gamma',]: #'delta', 'theta'
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
    
    rmin = np.min(df_band['rvalue'])
    rmax = np.max(df_band['rvalue'])
    
   # print(band, rmin, rmax)
   # nelson-gamma -0.0128, 0.123224
   # delta -0.3188405, 0.222338
   # theta -0.015, 0.019
    
    vlim = 0.1
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['rvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    ### create a 'difference' model ####
    null = df_band.loc[df_band['model'] == 'main_null', 'rvalue'].values
    full = df_band.loc[df_band['model'] == 'main_distributional_topdown_bottomup', 'rvalue'].values
    
    difs = full-null
    
    difdf = df_band.loc[df_band['model'] == 'main_null'].copy()
    difdf['model'] = ['difference']*len(difdf)
    difdf['rvalue'] = difs
    
    df_band.head()
    difdf.head()
    
    df_band = pd.concat([df_band,difdf])
    
    difrmin = np.min(difdf['rvalue'])
    difrmax = np.max(difdf['rvalue'])
   # print(band, difrmin, difrmax)
   # theta -0.009169474710822802 0.0087994601231513
   # delta -0.023627472506109803 0.03223891420651376
   # nelson-gamma -0.003546771814695501 0.012063579004031405
   
    vlim = 0.02
    difnorm = mcolors.Normalize(vmin=-vlim, vmax=vlim)
    difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)
    difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
    difvalues_for_cmap.sort()

    # get colors corresponding to values
    difcolors = difsm.to_rgba(difvalues_for_cmap)

    # create a proper mapping
    difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}
    
    fig,ax=plt.subplots(ncols=5, figsize=(10,5), width_ratios=[1,1,0.04,1,0.04],
                        constrained_layout=True)        
    brain_axes = [ax[0], ax[1], ax[3]]
      
    for ix, model in enumerate(['main_null', 'main_distributional_topdown_bottomup', 'difference']):
        
        # visualization
        brain =  mne.viz.Brain(
            'fsaverage',
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex='gainsboro', #"classic",
            alpha=1,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=model,
            silhouette=True
        )
    
        brain.add_annotation('aparc', borders=True, color='white')

        used_verts = []
        for subject in SUBJECTS:

            # load electrode positions
            electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') 
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
                        
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
                
                if value[0] > 0:
                    scale = 0.7
                else:
                    scale = 0.3
                
                # get color
                if model == 'difference':
                    color=difcolordict[value[0]]
                    
                else:
                    color=colordict[value[0]]
                
                # get coordinate
                coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] # get the one vertex
                
                # ensure all electrodes are visible
                if coord in used_verts:
                    coord += 1
                
                brain.add_foci(coord, hemi='lh', 
                               color=color, alpha=1, 
                               scale_factor=scale,
                               coords_as_verts=True)
                
                        
        # viz it
        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()
            
        brain_axes[ix].imshow(img)
        brain_axes[ix].set_axis_off()
        brain_axes[ix].set_title(title_dict[model], fontdict={'fontsize': 'x-large'})
        
    # plot colorbar
    plt.colorbar(sm, cax=ax[2], label='R$^{2}$-value', shrink=0.5)
    plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
         
    plt.suptitle(f'{band}',fontdict={'fontsize': 'xx-large'})
    
    #plt.tight_layout()
    if save:
        fig.savefig(f'{FIG_PATH}/{band}-rvals-raw-electrodes.svg')

# %% visualize the reconstruction accuracy for the smallest and largest model
# and their difference using a source morph
title_dict = {'main_null': 'base model',
              'main_distributional_topdown_bottomup': 'full model',
              'difference': 'difference'}

for band in ['theta', 'delta', 'nelson-gamma',]: #'delta', 'theta'
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
    
    rmin = np.min(df_band['rvalue'])
    rmax = np.max(df_band['rvalue'])
    
   # print(band, rmin, rmax)
   # nelson-gamma -0.0128, 0.123224
   # delta -0.3188405, 0.222338
   # theta -0.015, 0.019
    
    vlim = 0.01
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
   
    ### create a 'difference' model ####
    null = df_band.loc[df_band['model'] == 'main_null', 'rvalue'].values
    full = df_band.loc[df_band['model'] == 'main_distributional_topdown_bottomup', 'rvalue'].values
    
    difs = full-null
    
    difdf = df_band.loc[df_band['model'] == 'main_null'].copy()
    difdf['model'] = ['difference']*len(difdf)
    difdf['rvalue'] = difs
    
    df_band.head()
    difdf.head()
    
    df_band = pd.concat([df_band, difdf])
    
    difrmin = np.min(difdf['rvalue'])
    difrmax = np.max(difdf['rvalue'])
   # print(band, difrmin, difrmax)
   # theta -0.009169474710822802 0.0087994601231513
   # delta -0.023627472506109803 0.03223891420651376
   # nelson-gamma -0.003546771814695501 0.012063579004031405
   
    vlim = 0.01
    difnorm = mcolors.Normalize(vmin=-vlim, vmax=vlim)
    difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)
    difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
    difvalues_for_cmap.sort()

    # get colors corresponding to values
    difcolors = difsm.to_rgba(difvalues_for_cmap)

    # create a proper mapping
    difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}
    
    fig,ax=plt.subplots(ncols=5, figsize=(10,5), width_ratios=[1,1,0.04,1,0.04],
                            constrained_layout=True)        
    
    brain_axes = [ax[0], ax[1], ax[3]]
    
    for ix, model in enumerate(['main_null', 'main_distributional_topdown_bottomup', 'difference']):
                   
        # visualization
        fsavbrain = mne.viz.Brain(
            'fsaverage',
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex="classic",
            alpha=0.8,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=subject,
            silhouette=True)

        for subject in SUBJECTS:
            
            # create a source estimate
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
                 
            # sort the values to be in the right order and turn them into an evoked
            coefs = []
            for ch_name in surface_infos[subject]['ch_names']:
                val = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
                if len(val) == 0:
                    coefs.append(0) # channel was not part of the analysis
                elif len(val) == 1:
                    coefs.append(val[0])
                else:
                    # for some reason more than one value is present                    
                    break
                
                
            ecoefs = mne.EvokedArray(data=np.expand_dims(np.array(coefs), 1), tmin=0.0, info=surface_infos[subject])
            stc = mne.stc_near_sensors(ecoefs, transes[subject], subject, 
                                       subjects_dir=subjects_dir, 
                                       src=source_spaces[subject], 
                                       verbose=False)
            stc = morphs[subject].apply(stc)
            masked_stc = stc.copy()
            masked_stc.data = np.ma.masked_where(stc.data==0, stc.data)
            
            fsavbrain.add_data(masked_stc,
                           colormap='seismic',
                            fmin=-vlim,
                            fmid=0,
                            fmax=vlim,
                            hemi='lh',
                            scale_factor=5,
                            smoothing_steps=3,
                            colorbar=False,
                            transparent=True,
                            alpha=1
                            )
            
        # viz it
        fsavbrain.show_view(row=1, elevation=130)
        img = fsavbrain.screenshot()
        fsavbrain.close()
        
        brain_axes[ix].imshow(img)
        brain_axes[ix].set_axis_off()
        brain_axes[ix].set_title(title_dict[model], fontdict={'fontsize': 'x-large'})
        
    # plot colorbar
    plt.colorbar(sm, cax=ax[2], label='R$^{2}$-value', shrink=0.5)
    plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
         
    plt.suptitle(f'{band}')
    
    #plt.tight_layout()
        
    fig.savefig(f'{FIG_PATH}/{band}-rvals-raw-src-fsaverage.svg')

# %% meanwhile, let's do some splt features...
for band in ['nelson-gamma', 'delta', 'theta']: #'nelson-gamma', 'delta', 'theta', 
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    rmin = np.min(df_band['tvalue'])
    rmax = np.max(df_band['tvalue'])
    
  #  print(band, rmin, rmax)
   # nelson-gamma -49.541954069379685 31.085240717340557
   # delta -51.47733900770548 33.41955557162267
   # theta -52.26484266987435 28.76805429914996    
    vlim = 15
    
    fig,ax=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
    for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
        
        # create a brain
        fsavbrain = mne.viz.Brain(
            'fsaverage',
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex='classic',
            alpha=0.7,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=feature,
            silhouette=True
        )
    
    #  cortex="classic",
        for subject in SUBJECTS:
            
            # create a source estimate
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]
            
            # sort the values to be in the right order and turn them into an evoked
            coefs = []
            for ch_name in surface_infos[subject]['ch_names']:
                val = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
                if len(val) == 0:
                    coefs.append(0) # channel was not part of the analysis
                elif len(val) == 1:
                    coefs.append(val[0])
                else:
                    # for some reason more than one value is present                    
                    break
                
            ecoefs = mne.EvokedArray(data=np.expand_dims(np.array(coefs), 1), tmin=0.0, info=surface_infos[subject])
            
            stc = mne.stc_near_sensors(ecoefs, transes[subject], subject, 
                                       subjects_dir=subjects_dir, 
                                       src=source_spaces[subject], 
                                       verbose=False)
            stc = morphs[subject].apply(stc)
            
            fsavbrain.add_data(stc,
                               colormap='seismic',
                               fmin=-vlim,
                               fmax=vlim,
                               hemi='lh',
                               scale_factor=5,
                               smoothing_steps=3,
                               colorbar=False
                               )
          
        # viz it
        fsavbrain.show_view(row=1, elevation=130)
        img = fsavbrain.screenshot()
        fsavbrain.close()
        
        ax[ix].imshow(img)
        ax[ix].set_axis_off()
        ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
        plt.suptitle(f'{band}')
        plt.tight_layout()
        
        fig.savefig(f'{FIG_PATH}/{band}-rvals-pcoef-src-fsaverage.svg')

            
#%% visualize the effects for each feature on fsaverage for each pp separately
for band in ['delta', 'theta', 'nelson-gamma']: #'nelson-gamma', , 
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    rmin = np.min(df_band['tvalue'])
    rmax = np.max(df_band['tvalue'])
    
  #  print(band, rmin, rmax)
   # nelson-gamma -49.541954069379685 31.085240717340557
   # delta -51.47733900770548 33.41955557162267
   # theta -52.26484266987435 28.76805429914996
    
  #  if abs(rmin) >= rmax:
   #     vlim = abs(rmin) - 5
   # else:
    #    vlim = rmax - 5
    
    vlim = 30
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['tvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    
    for subject in SUBJECTS:
        # load electrode positions
        electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-coordinates-{method}.csv')
       
        if os.path.isfile(f'{FIG_PATH}/{subject}-{band}-rvals-pcoef-electrodes-fsaverage.svg'):
            continue
        
        fig,ax=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
        
        for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]
            
            # visualization
            brain = mne.viz.Brain(
                'fsaverage',
                "lh",
                "pial",
                subjects_dir=subjects_dir,
                cortex="classic",
                alpha=1,
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 3200),
                title=subject,
                silhouette=True)
            
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # get value

                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
                if len(value) == 0:
                    # bad electrode
                    continue
                
                if df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0] <= 0.05:
                    alpha = 1
                    scale = 0.7
                else:
                    alpha = 1
                    scale = 0.4
                
                # get color
                color=colordict[value[0]]
                
                # get coordinate
                coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x', 'y', 'z']]
                                
                brain.add_foci(coord, hemi='lh', 
                               color=color, alpha=alpha, 
                               scale_factor=scale)
                        
            # viz it
            brain.show_view(row=1, elevation=130)
            img = brain.screenshot()
            brain.close()
            
            ax[ix].imshow(img)
            ax[ix].set_axis_off()
            ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
        
        # plot colorbar
        plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
        plt.suptitle(f'{subject} / {band}')
        plt.tight_layout()
        
        if save:
            fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-pcoef-electrodes-fsaverage.svg')
            
#%%

# %% visualize all electrode positions mapped to fsaverage [not ideal]
fsavbrain = mne.viz.Brain(
    'fsaverage',
    "lh",
    "pial",
    subjects_dir=subjects_dir,
    cortex="classic",
    alpha=1,
    background="white",
    views=['lateral', 'medial'],
    size=(1600, 3200),
    title='all-electrodes',
    silhouette=True
)

# create legend
legend_elements = [Line2D([0], [0], color=c, label=subject, markerfacecolor=c, markersize=15) for c,subject in zip(colors, SUBJECTS)]

for sub_idx, subject in enumerate(SUBJECTS):
    
    # load electrode positions
    electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-coordinates-{method}.csv')
    coords = electrodes[['x', 'y', 'z']]
    
    fsavbrain.add_foci(coords, hemi='lh', 
                   color=colors[sub_idx],scale_factor=0.3)
  
fsavbrain.show_view(row=1,elevation=130)
img = fsavbrain.screenshot()
fsavbrain.close()
  
fig,ax=plt.subplots(figsize=(6,18))
ax.imshow(img)
ax.set_axis_off()
ax.legend(handles=legend_elements, loc='upper right', frameon=False)
plt.tight_layout()

if save:
    fig.savefig(f'{FIG_PATH}/electrode-locs-{method}.svg')

# %% individual locations mapped to fsaverage
for sub_idx, subject in enumerate(SUBJECTS):
        
    # load electrode positions
    electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-coordinates-{method}.csv')   
    coords = electrodes[['x', 'y', 'z']]

    # visualize it for each participant
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex="classic",
        alpha=0.6,
        background="white",
        views=['lateral', 'medial'],
        size=(800, 1600),
        title=subject,
        silhouette=True
    )
    brain.add_foci(coords, hemi='lh', color='blue', scale_factor=0.3)
    brain.show_view(row=1,elevation=130)
    img = brain.screenshot()
    brain.close()

    fig,ax=plt.subplots(figsize=(3,4))
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f'{subject}')
    plt.tight_layout()
    fig.savefig(f'{FIG_PATH}/{subject}/{subject}-fsav-electrodes-{method}.svg')
                           
   
        
   
# %% TRFs main effects?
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

not_in_best_model = {}

for band in ['nelson-gamma', 'delta', 'theta']: #'nelson-gamma', 'delta', 'theta', 

    not_in_best_model[band] = []

    fig,axes = plt.subplots(nrows=4, figsize=(6,12), sharex=True, sharey=True)
    ax_dict = {'surprisal': axes[0],
               'entropy': axes[1],
               'bottomup': axes[2],
               'topdown': axes[3]}
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    # find the positive & significant values
    signi = df_band.loc[(df_band['pvalue'] <= 0.05)&(df_band['tvalue'] > 0)]
    
    # loop over the subjects
    for subject in signi['subject'].unique():
        
        subj = signi.loc[signi['subject'] == subject]
        elec = electrode_positions[subject]
        
        for model in subj['best_model'].unique():
            
            mdl = subj.loc[subj['best_model'] == model]
            
            # load the TRF
            trf = load_trf(subject, band, model)
        
            for feature in mdl['feature'].unique():
                
                try:
                    data = trf[feature].data
                except KeyError:
                    not_in_best_model[band].append([subject, model, feature])
                    continue
                
                ax = ax_dict[feature]
                chs = mdl.loc[mdl['feature'] == feature, 'ch_name'].values
                
                for ch_name in chs:
                    
                    ch_ix = trf.info['ch_names'].index(ch_name)
                    vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
                    
                    color = color_dict[vert]
                    ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
                    ax.set_xmargin(0)
                    ax.plot(trf.times, trf[feature].data[ch_ix,:], color=color, lw=1, alpha=0.5)
                    ax.set_xlabel('Time (s)')
                    ax.set_ylabel('Coef (a.u.)')
                    ax.set_title(feature)

    
    sns.despine()
    plt.suptitle(band)
    plt.tight_layout()    
    fig.savefig(f'{FIG_PATH}/{band}-main-trfs-rgb.svg')
    
#%% visualize the main effects for top-down and bottom-up in 'shared' electrodes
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

not_in_best_model = {}

#%%
import scipy
win = scipy.signal.windows.gaussian(128, std=0.075*128)

for band in ['nelson-gamma', 'delta', 'theta']: #'nelson-gamma', 'delta', 'theta', 

    not_in_best_model[band] = []

    fig,axes = plt.subplots(nrows=2, figsize=(6,6), sharex=True, sharey=True)
    ax_dict = {'topdown': axes[0],
               'bottomup': axes[1]}
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    # find the positive & significant values
    # but only those that are significant for bottom-up and top-down
    signi = df_band.loc[(df_band['pvalue'] <= 0.05)&(df_band['tvalue'] > 0)&(df_band['feature'].isin(['topdown', 'bottomup']))]
    
    # loop over the subjects
    for subject in signi['subject'].unique():
        
        subj = signi.loc[signi['subject'] == subject]
        elec = electrode_positions[subject]
        
        for ch_name in subj['ch_name'].unique():
            
            ch_data = subj.loc[subj['ch_name'] == ch_name]
            
         #   if len(ch_data) < 2:
          #      continue # sensor does not encode both
                
           # else:
            model = ch_data['best_model'].values[0]

            trf = load_trf(subject, band, model)
        
            for feature in ['topdown', 'bottomup']:
                
                try:
                    data = trf[feature].data
                except KeyError:
                    not_in_best_model[band].append([subject, model, feature])
                    continue
                
                ax = ax_dict[feature]
                               
                ch_ix = trf.info['ch_names'].index(ch_name)
                vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
                
                dt = trf[feature].data[ch_ix,:]
                
                if band == 'nelson-gamma':
                    
                    # convolve with a gaussian window of 75 ms
                    dt = np.apply_along_axis(np.convolve, 0, dt, win, 'same')
                
                color = color_dict[vert]
                ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5, zorder=0)
                ax.set_xmargin(0)
                ax.plot(trf.times, dt, color=color, lw=2, alpha=0.5)
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Coef (a.u.)')
                ax.set_title(feature)

    
    sns.despine()
    plt.suptitle(band)
    plt.tight_layout()    
   # fig.savefig(f'{FIG_PATH}/{band}-main-trfs-rgb.svg')
    
    
    
    
    
    
    
    
    
    
    
    
    