# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:09:21 2025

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

# all used vertices for color mapping and indexing
# there are only 801 unique vertices in use (out of 1377 electrodes)
# so vertex index does not work. we must create a dataframe with all electrode positions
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

plt.rcParams['font.size'] = 22

# %% plot the findings
save=True

for band in ['nelson-gamma']:
       
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
    df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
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
    fig,axes=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,1,1,0.07])
        
    for ax, split_type in zip(axes, ['bottomup-surprisal', 'topdown-surprisal', \
                                         'bottomup-entropy', 'topdown-entropy']):
    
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
            electrodes = electrode_df[electrode_df['subject']==subject] #pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') 
            
            # loop over the channels
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # check in the main effects if they were not negative
                tvals = df_main.loc[(df_main['subject'] == subject)&(df_main['ch_name'] == ch_name)&(df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
                
                # if any of the t-values is sub-zero, we will skip this electrode
                if any(tvals < 0):
                    continue
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
                pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
                
                if pval <= 0.05:
                    alpha = 1
                    scale = 0.9 # get color
                    color=colordict[value[0]]
                    
                else:
                    alpha = 1
                    scale = 0.3
                    color=colordict[value[0]]
                
                if len(value) == 0:
                    # bad electrode
                    continue
                
                # get coordinate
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
        splitter = split_type.split('-')[-1]
        splitted = split_type.split('-')[0]
        ax.set_title(f'{splitted}\nsplit by {splitter}')
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label='percentile', shrink=0.5)
    plt.tight_layout()
    
    if save:
        fig.savefig(f'{FIG_PATH}/{band}-rvals-split-electrodes-fsaverage.svg')
            
# %% now with sensor position colors
save=False

for band in ['nelson-gamma']:
       
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
    df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    # add split type column
    # create a column with the split type
    df_band['split_type'] = np.zeros((len(df_band)))
    for model in df_band['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        df_band.loc[df_band['model']==model, 'split_type'] = [split_type]*len(df_band.loc[df_band['model']==model])

    # create frame
    fig,axes=plt.subplots(ncols=4, figsize=(20,10), width_ratios=[1,1,1,1])
        
    for ax, split_type in zip(axes,  ['bottomup-surprisal', 'topdown-surprisal', \
                                         'bottomup-entropy', 'topdown-entropy']):
    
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
            electrodes = electrode_df.loc[electrode_df['subject'] == subject] #pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') 
            
            # loop over the channels
            for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                
                # check in the main effects if they were not negative
                tvals = df_main.loc[(df_main['subject'] == subject)&(df_main['ch_name'] == ch_name)&(df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
                
                # if any of the t-values is sub-zero, we will skip this electrode
                if any(tvals < 0):
                    continue
                                
                coord = electrodes.loc[electrodes['ch_name'] == ch_name, 'vert'].values[0] # get the one vertex
                
                # get value
                value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
                pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
                
                if pval <= 0.05:
                    alpha = 1
                    scale = 0.9 # get color using vertex
                    color=electrodes.loc[electrodes['ch_name']==ch_name, ['r', 'g','b']].values
                    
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
        splitter = split_type.split('-')[-1]
        splitted = split_type.split('-')[0]
        ax.set_title(f'{splitted}\nsplit by {splitter}')
    
    plt.tight_layout()
    
    if save:
        fig.savefig(f'{FIG_PATH}/{band}-rvals-split-electrodes-fsaverage-rgb.svg')
