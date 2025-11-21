# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 14:15:04 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy
import mne
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import _rgb

from scipy.stats import percentileofscore

# %% 
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

# all used vertices
used_verts = np.concatenate([elec['vert'].values for _,elec in electrode_positions.items()])
vertidx = np.array([list(src[0]['vertno']).index(v) for v in used_verts])
locs = src[0]['rr'][used_verts]
x,y,z = locs.T

colors = _rgb(x,y,z)
color_dict = {v: tuple(c) for v,c in zip(used_verts, colors)}

# %%
for band in ['delta', 'nelson-gamma', 'theta']:
    
    band_results = []
    
    # load the rvalue from main effects
    # we use this to see which sensors are appropriate
    main_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    for subject in SUBJECTS:
        ch_names = surface_infos[subject].ch_names
        
        main_sub = main_rvals.loc[main_rvals['subject'] == subject]
        
        # pre-load the npy arrays
        split_rvals = {model: load_rvals(subject, band, model, is_random=False) for model in list(SPLIT_MAP.keys())}
        split_random = {model: load_rvals(subject, band, model, is_random=True) for model in list(SPLIT_MAP.keys())}
        
        for ch_name in main_sub['ch_name'].unique():
            
            main_ch = main_sub.loc[main_sub['ch_name'] == ch_name]
            
            # find index of this channel
            ch_idx = ch_names.index(ch_name)
            
            # see which features do * not negatively * contribute
            models_to_analyze = []
            fts = main_ch.loc[~((main_ch['tvalue'] < 0) & (main_ch['pvalue'] <= 0.05)), 'feature'].values
            
            # extract the models
            for model, mfts in SPLIT_MAP.items():
                if len(mfts) == len(fts) and sorted(mfts) == sorted(fts):
                    
                    # we found a model to analyze!
                    sys = split_rvals[model][ch_idx]
                    ran_dist = np.array([split_random[model][i][ch_idx] for i in range(len(split_random[model]))])
                    
                    # p-value - one-way, only when better!
                    
                    pvalue = (np.sum(ran_dist > sys) + 1) / (len(ran_dist) + 1)
                    percentile = percentileofscore(ran_dist, sys)
                
                    band_results.append({'band': band,
                                         'subject': subject,
                                         'ch_name': ch_name,
                                         'model': model,
                                         'percentile': percentile,
                                         'pvalue': pvalue,
                                         'sys_mean': sys,
                                         'random_mean': np.mean(ran_dist),
                                         'random_sd': np.std(ran_dist)})
                    
    
    band_df = pd.DataFrame(band_results)
    band_df.to_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
             
# %% plot the findings...
save=True
viz_method = 'electrodes'

for band in ['delta', 'nelson-gamma', 'theta']:
       
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
    
    # define color mapping 
    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=0, vmax=100)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_band['percentile'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)
    
    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}

    # add split type column
    # create a column with the split type
    df_band['split_type'] = np.zeros((len(df_band)))
    for model in df_band['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        df_band.loc[df_band['model']==model, 'split_type'] = [split_type]*len(df_band.loc[df_band['model']==model])

    # create frame
    fig,axes=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
        
    for ax, split_type in zip(axes, ['topdown-surprisal', 'bottomup-surprisal', \
                                         'topdown-entropy', 'bottomup-entropy']):
    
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
            title=split_type,
            silhouette=True)

        brain.add_annotation('aparc', borders=True, color='white')
        
        used_verts = []
        for subject in SUBJECTS:
            ch_names = surface_infos[subject].ch_names
                    
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['split_type'] == split_type)]
            
            if viz_method == 'source':
                # sort the values to be in the right order and turn them into an evoked
                coefs = []
                for ch_name in surface_infos[subject]['ch_names']:
                    
                    
                    val = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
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
                
                brain.add_data(masked_stc,
                               colormap='seismic',
                                fmin=0,
                                fmid=50,
                                fmax=100,
                                hemi='lh',
                                scale_factor=5,
                                smoothing_steps=3,
                                colorbar=False,
                                transparent=True,
                                alpha=1
                                )
                
            elif viz_method == 'electrodes':
                
                # get the locations 
                electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') 
                
                # loop over the channels
                for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                    
                    # get value
                    value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
                    pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
                    
                    if pval <= 0.05:
                        alpha = 1
                        scale = 0.7 # get color
                        color=colordict[value[0]]
                        
                    else:
                        alpha = 1
                        scale = 0.3
                        color=colordict[value[0]]
                    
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
                    
                    brain.add_foci(coord, hemi='lh', 
                                   color=color, alpha=alpha, 
                                   scale_factor=scale,
                                   coords_as_verts=True
                                   )
                
                    used_verts.append(coord)
                
        brain.show_view(row=1, elevation=130)
        img=brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(split_type)
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label='percentile', shrink=0.5)
    plt.suptitle(f'{band}')
    plt.tight_layout()
    
    if save:
        if viz_method == 'source':
            fig.savefig(f'{FIG_PATH}/{band}-rvals-split-src-fsaverage.svg')
    
        elif viz_method == 'electrodes':
            fig.savefig(f'{FIG_PATH}/{band}-rvals-split-electrodes-fsaverage.svg')
            
# %% now with sensor position colors
save=True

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

    # create frame
    fig,axes=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
        
    for ax, split_type in zip(axes, ['topdown-surprisal', 'bottomup-surprisal', \
                                         'topdown-entropy', 'bottomup-entropy']):
    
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
            title=split_type,
            silhouette=True)

        brain.add_annotation('aparc', borders=True, color='white')
        
        used_verts = []
        for subject in SUBJECTS:
            ch_names = surface_infos[subject].ch_names
                    
            df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['split_type'] == split_type)]
                
            # get the locations 
            electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') 
            
            # loop over the channels
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] # get the one vertex
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
                pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
                
                if pval <= 0.05:
                    alpha = 1
                    scale = 0.9 # get color using vertex
                    color=color_dict[coord]
                    
                else:
                    alpha = 0.5
                    scale = 0.2
                    color='black'
                
                if len(value) == 0:
                    # bad electrode
                    continue
                
                # ensure all electrodes are visible
                if coord in used_verts:
                    if pval > 0.05:
                        continue # no need to plot an electrode that is already in use if no effect
                    
                    else:
                        coord += 1
                
                brain.add_foci(coord, hemi='lh', 
                               color=color, alpha=alpha, 
                               scale_factor=scale,
                               coords_as_verts=True
                               )
            
                used_verts.append(coord)
                
        brain.show_view(row=1, elevation=130)
        img=brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(split_type)
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label='percentile', shrink=0.5)
    plt.suptitle(f'{band}')
    plt.tight_layout()
    
    if save:
        if viz_method == 'source':
            fig.savefig(f'{FIG_PATH}/{band}-rvals-split-src-fsaverage.svg')
    
        elif viz_method == 'electrodes':
            fig.savefig(f'{FIG_PATH}/{band}-rvals-split-electrodes-fsaverage-rgb.svg')
# %% plot the differences with rgb colors