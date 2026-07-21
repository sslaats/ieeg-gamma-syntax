# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:09:21 2025

@author: slaats
"""
import numpy as np
import pandas as pd
import scipy
import mne

from ieegTRFs.config import *

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# %% settings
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
save=True

# %% plot the findings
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
        "pial",
        subjects_dir=subjects_dir,
        title=split_type,
        **brain_kwargs)

  #  brain.add_annotation('aparc', borders=True, color='white')
    
    used_verts = []
    for subject in SUBJECTS:
                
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
                scale = 0.8 # get color
                color=colordict[value[0]]
                
            else:
                alpha = 1
                scale = 0.3
                color=colordict[value[0]]
            
            if len(value) == 0:
                # bad electrode
                continue
            
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x', 'y', 'z']].values[0] # get the one vertex
            
            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False)
        
            used_verts.append(coord)
            
    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
    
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
            
# %% now sensor position colors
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

#%%
# create frame
fig,axes=plt.subplots(ncols=4, figsize=(20,10), width_ratios=[1,1,1,1])
    
for ax, split_type in zip(axes,  ['bottomup-surprisal', 'topdown-surprisal', \
                                     'bottomup-entropy', 'topdown-entropy']):

     # visualization
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        title=split_type,
        **brain_kwargs)

  #  brain.add_annotation('aparc', borders=True, color='white')
    
    used_verts = []
    for subject in SUBJECTS:                   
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
                            
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x', 'y', 'z']].values # get the one vertex
            
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
            
            if pval <= 0.05:
                alpha = 1
                scale = 0.8 # get color using vertex
                color=electrodes.loc[electrodes['ch_name']==ch_name, ['r', 'g','b']].values
                
            else:
                alpha = 0.5
                scale = 0.3
                color='black'
            
            if len(value) == 0:
                # bad electrode
                continue
            
            
            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False)
        
            used_verts.append(coord)
            
    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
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

# %% Print the other effects of the significant electrodes
for split_type in ['bottomup-surprisal', 'topdown-surprisal', \
                                     'bottomup-entropy', 'topdown-entropy']:
    print(split_type)
    n_elec = {ft: [] for ft in ['surprisal', 'entropy', 'bottomup', 'topdown']}
    for subject in SUBJECTS:                   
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
                            
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x', 'y', 'z']].values # get the one vertex
            
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
            
            if pval <= 0.05:
                positive_feats = df_main.loc[(df_main['subject']==subject)&\
                                             (df_main['ch_name']==ch_name)&\
                                             (df_main['coef']>=0)&\
                                             (df_main['pvalue']<=0.05), 'feature'].values

                if len(positive_feats) == 0:
                    continue
                else:
                    for f in positive_feats:
                        n_elec[f].append(ch_name)
                        
    for f_, ch_ in n_elec.items():
        print(f'{f_}: {len(ch_)} electrodes')
        

# %% add the split electrodes onto the scatterplot
df_split = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
df_main = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')

df_split['split_type'] = np.zeros((len(df_split)))
for model in df_split['model'].unique():
    # get the split features present in the model
    split_type = FEATURES_SPLIT[model][-1:][0].split('_')
    split_type = '-'.join([split_type[0],split_type[-1]])
    
    df_split.loc[df_split['model']==model, 'split_type'] = [split_type]*len(df_split.loc[df_split['model']==model])

raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')

# get the significant effects of the split analysis
# and highlight them on the distribution plot
signi_chans = {split_type: [] for split_type in ['bottomup-surprisal', 'topdown-surprisal', \
                                     'bottomup-entropy', 'topdown-entropy']}

for split_type in signi_chans.keys():
    for subject in SUBJECTS:
        
        df_ft = df_split.loc[(df_split['subject'] == subject) &
                             (df_split['split_type'] == split_type)]
        
        # loop over the channels
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
            
            # check in the main effects if they were not negative
            tvals = df_main.loc[(df_main['subject'] == subject)&
                                (df_main['ch_name'] == ch_name)&
                                (df_main['feature'].isin(split_type.split('-'))), 'tvalue'].values
            
            # if any of the t-values is sub-zero, we will skip this electrode
            # because the feature reduced reconstruction accuracy
            if any(tvals < 0):
                continue
            
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'percentile'].values
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
            
            if pval <= 0.05:
                
                signi_chans[split_type].append((subject,ch_name))

# %% all yeo johnson transformed
split_cols = {k: c for k,c in zip(signi_chans.keys(), sns.color_palette('colorblind'))}

# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['c_yeo'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic') #'coolwarm'
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
  
# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band['c_yeo'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

# yeo-johnson transform the variables
r_base = raw_rvals.loc[raw_rvals['model']=='main_null']

r_base['r_yeo'] = scipy.stats.yeojohnson(r_base['rvalue'])[0]
df_band['t_yeo'] = np.zeros(len(df_band))
df_band['c_yeo'] = np.zeros(len(df_band))

for feature in ['surprisal', 'entropy', 'bottomup', 'topdown']:

    df_band.loc[df_band['feature'] == feature, 't_yeo'] = scipy.stats.yeojohnson(df_band.loc[df_band['feature'] == feature,'tvalue'])[0]
    df_band.loc[df_band['feature'] == feature,'c_yeo'] = scipy.stats.yeojohnson(df_band.loc[df_band['feature'] == feature,'coef'])[0]

fig,axes=plt.subplots(ncols=5, figsize=(20,7.5), width_ratios=[1,1,1,1,0.07])

for ax,feature in zip(axes,['surprisal', 'entropy', 'bottomup', 'topdown']):

    ax.axhline(0, color='gray', lw=1, ls='--', zorder=0)
    #ax.set_xscale('log')
    ax.set_ylim(-50.5, 32)
    
    if feature == 'surprisal':
       # legend_elements = [Line2D([0],[0], color='w', markeredgecolor='k', marker='x',label='*', markersize=10, linewidth=2),
        #                   Line2D([0],[0], color='w', markeredgecolor='k', marker='+', label='N.S.', markersize=10, linewidth=2)]
        legend_elements = [Line2D([0],[0], color='w', markeredgecolor=c, marker='*',label=sp, markersize=15, linewidth=3) for sp,c in split_cols.items()]
        
        ax.legend(handles=legend_elements, frameon=False, loc='lower left', fontsize='small')
    else:
        ax.yaxis.set_visible(False)
        
    for subject in SUBJECTS:
        
        coefs = df_band.loc[(df_band['feature'] == feature)&(df_band['subject']==subject)]
        
        for ch_name in coefs['ch_name'].unique():
            p = coefs.loc[coefs['ch_name']==ch_name, 'pvalue'].values
            
            if p > 0.05:
                size=30
                alpha=0.6
                marker='+'
                width=1
                edgecolors=None
                zorder=None
                
            else:
                size=40
                width=2
                alpha=0.8
                marker='x'
                edgecolors=None
                zorder=None
                
            for split_type,split_chans in signi_chans.items():
                if feature in split_type.split('-'):
                
                    if (subject,ch_name) in split_chans:
                        size=300
                        width=3 
                        marker='*'
                        alpha=1 
                        edgecolors=split_cols[split_type]
                        zorder=1000
                
            t = coefs.loc[coefs['ch_name']==ch_name, 't_yeo'].values
            c = coefs.loc[coefs['ch_name']==ch_name, 'c_yeo'].values
            r = r_base.loc[(r_base['subject']==subject)&(r_base['ch_name']==ch_name),'r_yeo'].values #raw_means.loc[(raw_means['subject']==subject)&(raw_means['ch_name']==ch_name), 'r_mean'].values
            
            ax.scatter(r, t, marker=marker, s=size, linewidths=width, 
                       edgecolors=edgecolors, color=colordict[c[0]],alpha=alpha,
                       zorder=zorder)

    ax.set_xlabel('R$^{2}$-value\nof base model')
    ax.set_ylabel('t-value')
    ax.set_title(feature)
    
plt.colorbar(sm, cax=axes[-1], label='Coef. (a.u.)', shrink=0.5)
plt.tight_layout()
sns.despine()

fig.savefig(f'{FIG_PATH}/{band}-rval-coef-split-relationship-YEO.svg')