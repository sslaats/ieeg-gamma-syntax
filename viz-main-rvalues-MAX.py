# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 09:42:27 2025

@author: slaats
"""
import numpy as np
import pandas as pd
import mne
import scipy
import sklearn

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from ieegTRFs.config import *
from ieegTRFs.utils import powerset

# individual subject colors
colors = sns.color_palette('Spectral', len(SUBJECTS))

# surface info & source info
electrode_df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/electrodes-locs-affine-rgb.csv')
plt.rcParams['font.size'] = 22

brain_kwargs = dict(alpha=1,
                    background="white",
                    views=['lateral', 'medial'],
                    size=(1600, 3200),
                    silhouette=True,
                    units='m')

band = 'nelson-gamma'
save = True

# %% 0. plot the skipped channels/used channels (Supplementary Figure 2)
skipped = pd.read_csv(f'{RES_PATH}/{band}-rvals-negative-electrodes.csv')
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')

# visualization
brain = mne.viz.Brain(
    'fsaverage',
    "lh",
    "pial",
    cortex='gainsboro',
    views=['lateral','medial'],
    view_layout='horizontal',
    alpha=1,
    background="white",
    size=(3200, 1600),
    subjects_dir=subjects_dir,
    units='m')

fig,ax=plt.subplots(figsize=(15,7.5))

n_used = 0
n_skipped = 0

for subject in SUBJECTS:

    # subject-specific info
    electrodes = electrode_df.loc[electrode_df['subject'] == subject]
    df_ft = df_band.loc[(df_band['subject'] == subject)]
    sk = skipped.loc[skipped['subject'] == subject]
    
    skipped_coords = np.vstack([electrodes.loc[electrodes['ch_name']==skip_elec, ['x','y','z']].values[0] 
                                      for skip_elec in sk['ch_name'].unique()])
    
    used_coords = np.vstack([electrodes.loc[electrodes['ch_name']==used_elec, ['x','y','z']].values[0] 
                   for used_elec in df_ft['ch_name'].unique()])
                                      
    brain.add_foci(skipped_coords, hemi='lh', 
                   color='orange', alpha=1, 
                   scale_factor=0.25
                   )
                             
    brain.add_foci(used_coords, hemi='lh', 
                   color='blue', alpha=1, 
                   scale_factor=0.25,
                   )
    
    n_used += used_coords.shape[0]
    n_skipped += skipped_coords.shape[0]
        
# viz it
brain.show_view(distance=0.35)
brain.show_view(col=1, elevation=130, distance=0.32)
img = brain.screenshot()
brain.close()

ax.imshow(img)
ax.set_axis_off()
ax.set_title(f'Unanalyzed electrodes in orange (N = {n_skipped}; max R$^{2}$-value < 0)\nAnalyzed in blue (N = {n_used})')
fig.savefig(f'{FIG_PATH}/{band}-analyzed-electrodes.svg')
            
# %% 1. visualize the reconstruction accuracy for the smallest and largest model
# and their difference
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2-MAX.csv')
title_dict = {'main_null': 'base model',
              'main_distributional_topdown_bottomup': 'full model',
              'difference': 'difference'}

# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['rvalue'], 97.5)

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
 
df_band = pd.concat([df_band,difdf])
difvlim = np.percentile(difdf['rvalue'], 97.5)
difnorm = mcolors.Normalize(vmin=-difvlim, vmax=difvlim)
difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)
difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
difvalues_for_cmap.sort()

# get colors corresponding to values
difcolors = difsm.to_rgba(difvalues_for_cmap)

# create a proper mapping
difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}

# %% 1a. by-subject-results for the largest and smallest model
for subject in SUBJECTS:
    
     #################################
     ### create folder for subject ###
     #################################
     if not os.path.isdir(f'{FIG_PATH}/{subject}'):
         os.mkdir(f'{FIG_PATH}/{subject}')
     else:
         pass
     
     if subject in ['sub-06', 'sub-24']:
         electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native.csv')
     else:
         electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native-pial.csv')
    
     fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,0.04,1,0.04],
                         constrained_layout=True)        
     
     brain_axes = [ax[0], ax[1], ax[3]]
     for ix, model in enumerate(['main_null', 'main_distributional_topdown_bottomup', 'difference']):
         
         df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
         
         # visualization
         brain = mne.viz.Brain(
             subject,
             "lh",
             "pial",
             cortex='low_contrast',
             subjects_dir=subjects_dir,
             **brain_kwargs)
         
         for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
             
             # get value
             value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
             
             scale = 0.6
             
             # get color
             if model == 'difference':
                 color=difcolordict[value[0]]
                 
             else:
                 color=colordict[value[0]]
             
             # get coordinate from surface_infos
             coord = electrodes.loc[(electrodes['subject']==subject)&
                                      (electrodes['ch_name']==ch_name),
                                      ['x','y','z']].values
                                      
             brain.add_foci(coord, hemi='lh', 
                            color=color, alpha=1, 
                            scale_factor=scale,
                            )
                     
         # viz it
         brain.show_view(row=1, elevation=130)
         img = brain.screenshot()
         brain.close()
         
         brain_axes[ix].imshow(img)
         brain_axes[ix].set_axis_off()
         brain_axes[ix].set_title(title_dict[model])
     
     # plot colorbar
     plt.colorbar(sm, cax=ax[2], label='R$^{2}$-value', shrink=0.5)
     plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
          
     plt.suptitle(f'{subject}')
     
     #plt.tight_layout()
     if save:  
         fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-raw-electrodes.svg')
     
# %% 1b. all results for the smallest and largest model on fsaverage
fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,0.04,1,0.04],
                     constrained_layout=True)        
brain_axes = [ax[0], ax[1], ax[3]]
   
for ix, model in enumerate(['main_null', 'main_distributional_topdown_bottomup', 'difference']):
     
    # visualization
    brain =  mne.viz.Brain(
        'fsaverage',
        "lh",
        subjects_dir=subjects_dir,
        cortex='low_contrast',
        **brain_kwargs)

    for subject in SUBJECTS:

        # load electrode positions
        electrodes = electrode_df.loc[electrode_df['subject'] == subject]
        df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
                     
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
             
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
             
            if value[0] > 0:
                scale = 0.35
            else:
                scale = 0.35
             
            # get color
            if model == 'difference':
                color=difcolordict[value[0]]
                 
            else:
                color=colordict[value[0]]
             
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values

            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=1, 
                           scale_factor=scale,
                           coords_as_verts=False)
             
                     
    # viz it
    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
    img = brain.screenshot()
    brain.close()
         
    brain_axes[ix].imshow(img)
    brain_axes[ix].set_axis_off()
    brain_axes[ix].set_title(title_dict[model])
     
# plot colorbar
plt.colorbar(sm, cax=ax[2], label='R$^{2}$-value', shrink=0.5)
plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
     
#plt.tight_layout()
if save:
    fig.savefig(f'{FIG_PATH}/{band}-rvals-raw-electrodes.svg')
        
# %% 2. visualize the t-values for each feature
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')
raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')

# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['tvalue'], 97.5)
  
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

#%%
# 2a. By-subject plots.
for subject in SUBJECTS:
    
    if subject in ['sub-06', 'sub-24']:
        electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native.csv')
    else:
        electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native-pial.csv')
      
    fig,ax=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
      
    for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
        df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]
          
        # visualization
        brain = mne.viz.Brain(
              subject,
              "lh",
              "pial",
              subjects_dir=subjects_dir,
              cortex="low_contrast",
              **brain_kwargs)
          
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
            # get value
            t = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values[0]
            p = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue_max'].values[0]
            
           # r = raw_rvals.loc[(raw_rvals['subject'] == subject)&
            #                  (raw_rvals['ch_name'] == ch_name)]
            
            color = colordict[t]
            
            if p <= 0.05:
                alpha = 1.0
                scale = 0.8
            else:
                alpha = 1.0
                scale = 0.4
                
            
           # if np.max(r['rvalue']) < 0:
                # bad electrode
            #    alpha = 0.8
             #   scale = 0.1
              #  color = np.array([0.0, 0.0, 0.0, 1.0])
            
          #  else:
           #     color = colordict[value[0]]
            #    alpha = 1
             #   scale = 0.4
                                  
            # get coordinate from surface_infos
            coord = electrodes.loc[electrodes['ch_name']==ch_name, ['x', 'y', 'z']].values
                             
            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False)
                      
        # viz it
        brain.show_view(distance=0.35)
        brain.show_view(row=1, elevation=130,distance=0.33)
        img = brain.screenshot()
        brain.close()
          
        ax[ix].imshow(img)
        ax[ix].set_axis_off()
        ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
      
    # plot colorbar
    plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
    plt.suptitle(f'{subject}')
    plt.tight_layout()
    
    if save:
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-pcoef-electrodes-MAX.svg')
               
# %% 2b. All features on fsaverage (figure 6)
fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,1,1,0.07])
for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    
    # create a brain
    fsavbrain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex='low_contrast',
        **brain_kwargs
    )

    for subject in SUBJECTS:
        
        # get electrode positions
        electrodes = electrode_df.loc[electrode_df['subject'] == subject]
        
        # get the values for this subject
        df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]

        # loop over the channels
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
            
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue_max'].values[0]
            
            r = raw_rvals.loc[(raw_rvals['subject'] == subject)&
                              (raw_rvals['ch_name'] == ch_name)]
            
            color = colordict[value[0]]
            alpha = 1
            
            if pval > 0.05:
                # effect not significant
                scale = 0.2
            
            else:
                scale = 0.4
            
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values
                    
            fsavbrain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False
                           )
                    
    # viz it
    fsavbrain.show_view(distance=0.35)
    fsavbrain.show_view(row=1, elevation=130,distance=0.33)
    img = fsavbrain.screenshot()
    fsavbrain.close()
    
    ax[ix].imshow(img)
    ax[ix].set_axis_off()
    ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
    
# plot colorbar
plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
plt.tight_layout()

if save: 
    fig.savefig(f'{FIG_PATH}/{band}-rvals-pcoef-electrodes-MAX.svg')
    
# %% 3. Visualize the coefficients per feature
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')
raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')

t_scale=False

# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['coef'], 97.5)
t_vlim = np.percentile(df_band['tvalue'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
  
# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band['coef'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,1,1,0.07])
for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    
    # create a brain
    fsavbrain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex='low_contrast',
        **brain_kwargs
    )

    for subject in SUBJECTS:
        
        # get electrode positions
        electrodes = electrode_df.loc[electrode_df['subject'] == subject]
        
        # get the values for this subject
        df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['feature'] == feature)]

        # loop over the channels
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
            
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'coef'].values
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue_max'].values[0]
            
            r = raw_rvals.loc[(raw_rvals['subject'] == subject)&
                              (raw_rvals['ch_name'] == ch_name)]
            
            color = colordict[value[0]]
            alpha = 1
            
            tval =  df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
            
            if pval > 0.05:
                   # effect not significant
                   scale = 0.2
            else:
                if t_scale:
                    if t >= t_vlim:
                        scale = 0.2 + abs(t_vlim)/20
                    else:
                        scale = 0.2 + abs(t)/20
                        
                else:
                    scale = 0.4
            
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values
                    
            fsavbrain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False
                           )
                    
    # viz it
    fsavbrain.show_view(distance=0.35)
    fsavbrain.show_view(row=1, elevation=130,distance=0.33)
    img = fsavbrain.screenshot()
    fsavbrain.close()
    
    ax[ix].imshow(img)
    ax[ix].set_axis_off()
    ax[ix].set_title(feature, fontdict={'fontsize': 'large'})
    
# plot colorbar
plt.colorbar(sm, cax=ax[-1], label='Coef. (a.u.)', shrink=0.5)
plt.tight_layout()

if save: 
    fig.savefig(f'{FIG_PATH}/{band}-rvals-pcoef-coefs-electrodes-MAX.svg')

# %% sanity check figure 1: pick the smallest model 
# then, check the reconstruction accuracy increase for each feature
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')

# remove the electrodes that were not included in the analyses above
skipped = pd.read_csv(f'{RES_PATH}/{band}-rvals-negative-electrodes.csv')
skipped_tuples = [(row['subject'], row['ch_name']) for i,row in skipped.iterrows()]

filt = []
for i,row in df_band.iterrows():
    if (row['subject'], row['ch_name']) in skipped_tuples:
        filt.append(False)
    else:
        filt.append(True)
    
df_band = df_band.loc[filt]

difvlim = 0.001
difnorm = mcolors.Normalize(vmin=-difvlim, vmax=difvlim)
difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)

# 2b. All features on fsaverage (supplementary 3)
fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,1,1,0.07])

for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    
    ### create a 'difference' model ####
    # get the model that has this feature but no others
    null = df_band.loc[df_band['model'] == 'main_null', 'rvalue'].values
    
    plot_fts = FEATURES['main_null'] + [feature]
    for mdl,fts in FEATURES.items():
        if fts == plot_fts:
            plot_mdl = mdl
    print(feature, plot_mdl)
            
    contrast = df_band.loc[df_band['model'] == plot_mdl, 'rvalue'].values
 
    difs = contrast-null
    difdf = df_band.loc[df_band['model'] == 'main_null'].copy()
    difdf['model'] = ['difference']*len(difdf)
    difdf['rvalue'] = difs
     
    difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
    difvalues_for_cmap.sort()
    
    # get colors corresponding to values
    difcolors = difsm.to_rgba(difvalues_for_cmap)
    
    # create a proper mapping
    difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}

    # create a brain
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex='low_contrast',
        **brain_kwargs
    )
    
    for subject in SUBJECTS:

        # load electrode positions
        electrodes = electrode_df.loc[electrode_df['subject'] == subject]
        df_ft = difdf.loc[(difdf['subject'] == subject)]
                                     
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                         
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
            scale = 0.4             
            color=difcolordict[value[0]]
                 
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values

            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=1, 
                           scale_factor=scale,
                           coords_as_verts=False)
             
                     
    # viz it
    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
    img = brain.screenshot()
    brain.close()
         
    ax[ix].imshow(img)
    ax[ix].set_axis_off()
    ax[ix].set_title(f'{feature}')

plt.suptitle('Base plus feature - Base (raw values)')
# plot colorbar
plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
plt.tight_layout()

if save: 
    fig.savefig(f'{FIG_PATH}/{band}-rvals-raw-null-contrast-electrodes.svg')

# %% sanity check figure 2 (Supplementary Figure 4): for every sensor, pick the largest model
# then, check the reconstruction accuracy decrease for each feature
difvlim = 0.001
difnorm = mcolors.Normalize(vmin=-difvlim, vmax=difvlim)
difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)

# 2b. All features on fsaverage (supplementary 3)
fig,ax=plt.subplots(ncols=5, figsize=(20,10), width_ratios=[1,1,1,1,0.07])

for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    
    ### create a 'difference' model ####
    # get the model that has this feature but no others
    full = df_band.loc[df_band['model'] == 'main_distributional_topdown_bottomup', 'rvalue'].values
    plot_fts = FEATURES['main_distributional_topdown_bottomup'].copy()
    plot_fts.remove(feature)
    for mdl,fts in FEATURES.items():
        if fts == plot_fts:
            plot_mdl = mdl
    print(feature, plot_mdl)
            
    contrast = df_band.loc[df_band['model'] == plot_mdl, 'rvalue'].values
 
    difs = full-contrast
    difdf = df_band.loc[df_band['model'] == 'main_null'].copy()
    difdf['model'] = ['difference']*len(difdf)
    difdf['rvalue'] = difs

    difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
    difvalues_for_cmap.sort()
    
    # get colors corresponding to values
    difcolors = difsm.to_rgba(difvalues_for_cmap)
    
    # create a proper mapping
    difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}

    # create a brain
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex='low_contrast',
        **brain_kwargs
    )
    
    for subject in SUBJECTS:

        # load electrode positions
        electrodes = electrode_df.loc[electrode_df['subject'] == subject]
        df_ft = difdf.loc[(difdf['subject'] == subject)]
                                     
        for cix, ch_name in enumerate(df_ft['ch_name'].unique()):
                         
            # get value
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'rvalue'].values
            scale = 0.4             
            color=difcolordict[value[0]]
                 
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values

            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=1, 
                           scale_factor=scale,
                           coords_as_verts=False)
             
                     
    # viz it
    brain.show_view(distance=0.35)
    brain.show_view(row=1, elevation=130,distance=0.33)
    img = brain.screenshot()
    brain.close()
         
    ax[ix].imshow(img)
    ax[ix].set_axis_off()
    ax[ix].set_title(f'{feature}')

plt.suptitle('Full - Full minus feature (raw values)')
# plot colorbar
plt.colorbar(difsm, cax=ax[-1], label=r'$\Delta$R$^{2}$-value', shrink=0.5)
plt.tight_layout()

if save: 
    fig.savefig(f'{FIG_PATH}/{band}-rvals-raw-full-contrast-electrodes.svg')

# %% Tiny comparison between increases/decreases for full/null
# a histogram does not show much (a lot of zeros)
for ix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    
    # full 
    full = df_band.loc[df_band['model'] == 'main_distributional_topdown_bottomup', 'rvalue'].values
    plot_fts = FEATURES['main_distributional_topdown_bottomup'].copy()
    plot_fts.remove(feature)
    for mdl,fts in FEATURES.items():
        if fts == plot_fts:
            plot_mdl = mdl
            
    contrast = df_band.loc[df_band['model'] == plot_mdl, 'rvalue'].values
 
    fulldifs = full-contrast
    
    # null increases
    null = df_band.loc[df_band['model'] == 'main_null', 'rvalue'].values
    
    plot_fts = FEATURES['main_null'] + [feature]
    for mdl,fts in FEATURES.items():
        if fts == plot_fts:
            plot_mdl = mdl
           
    contrast = df_band.loc[df_band['model'] == plot_mdl, 'rvalue'].values
 
    nulldifs = contrast-null
    print(f'{feature}: null difference = {np.mean(nulldifs)}, full difference = {np.mean(fulldifs)}, mean difference between these = {np.mean(nulldifs-fulldifs)}')
        
# %% A plot with the combinations in each electrode
combis = list([tuple(sorted(t)) for t in powerset(['surprisal', 'entropy', 'bottomup', 'topdown'])])

# load the values to find the observed
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')
df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name'] # to correct for some sensors having the same name
signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue_max'] <= 0.05)]

# a set of features   
combicount = {combi:0 for combi in combis}
combi_channels = {combi:[] for combi in combis}

for channel in df_band['unique_ch_id'].unique():
    ch_data = df_band.loc[df_band['unique_ch_id'] == channel]
    
    # get the significant features
    fts = ch_data.loc[(ch_data['coef'] >= 0)&(ch_data['pvalue_max'] <= 0.05), 'feature'].values
    combi_channels[tuple(sorted(fts))].append(channel)
    
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P']
fig, axes = plt.subplots(ncols=4,nrows=4, figsize=(20,30))

for combi,ax,lab in zip(combis, axes.flat, labels):
    
    brain = mne.viz.Brain('fsaverage',
                            "lh",
                            "pial",
                            subjects_dir=subjects_dir,
                            cortex='gainsboro',
                            title=str(combi),
                            alpha=1,
                            background="white",
                            views=['lateral', 'medial'],
                            size=(2000, 3200),
                            silhouette=True,
                            units='m')
    
    channels = combi_channels[combi]
    coords = [electrode_df.loc[(electrode_df['subject'] == ch.split('_')[0])&(electrode_df['ch_name'] == ch.split('_')[1]), ['x','y','z']].values[0]
              for ch in channels]
    colors = [electrode_df.loc[(electrode_df['subject'] == ch.split('_')[0])&(electrode_df['ch_name'] == ch.split('_')[1]), ['r','g','b']].values[0]
              for ch in channels]
    
    for coord,color in zip(coords,colors):
        brain.add_foci(coord,hemi='lh', 
                       color=color, alpha=1, 
                       scale_factor=0.7,
                       coords_as_verts=False)
        
    # viz it
    brain.show_view(distance=0.3)
    brain.show_view(row=1, elevation=130, distance=0.28)
    
    img = brain.screenshot()
    brain.close()
        
    ax.imshow(img)
    ax.text(x=-350, y=-300, s=lab,fontsize='large', fontweight='bold') # 
    ax.set_axis_off()
    
    if len(combi) == 0:
        title = 'No contributing features'
    
    elif len(combi) == 1:
        title = f'{combi[0]}'
    
    elif len(combi) == 2:
        title = ' & '.join(combi)
        
    elif len(combi) == 3:
        title = f'{combi[0]}, {combi[1]}\n& {combi[2]}'
        
    elif len(combi) == 4:
        title = f'{combi[0]}, {combi[1]}\n{combi[2]} & {combi[3]}'
    
    ax.set_title(f'{title}\n(N = {len(channels)})')
    
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/{band}-rvals-feature-combinations-MAX.svg')

#%% Grouping for 'syntax' and 'statistics'
synt_combis = [('bottomup',),  ('topdown',), ('bottomup', 'topdown')]
stat_combis = [ ('surprisal',), ('entropy',),  ('entropy', 'surprisal'),]
syntstat = [('bottomup', 'surprisal'),  ('surprisal', 'topdown'), ('bottomup', 'entropy'),
            ('entropy', 'topdown'), ('bottomup', 'entropy', 'surprisal'),
             ('entropy', 'surprisal', 'topdown'), ('bottomup', 'surprisal', 'topdown'),
             ('bottomup', 'entropy', 'topdown'), ('bottomup', 'entropy', 'surprisal', 'topdown') ]

fig,axes=plt.subplots(ncols=3, figsize=(15,10))
for combitype,title,ax in zip([synt_combis, stat_combis, syntstat], 
                              ['syntax', 'probability', 'both'], axes):
    
    nchan=0
    brain = mne.viz.Brain('fsaverage',
                            "lh",
                            "pial",
                            subjects_dir=subjects_dir,
                            cortex='gainsboro',
                            alpha=1,
                            background="white",
                            views=['lateral', 'medial'],
                            size=(2000, 3200),
                            silhouette=True,
                            units='m')
        
    for combi in combitype:
        channels = combi_channels[combi]
        nchan += len(channels)
        coords = [electrode_df.loc[(electrode_df['subject'] == ch.split('_')[0])&(electrode_df['ch_name'] == ch.split('_')[1]), ['x','y','z']].values[0]
                  for ch in channels]
        colors = [electrode_df.loc[(electrode_df['subject'] == ch.split('_')[0])&(electrode_df['ch_name'] == ch.split('_')[1]), ['r','g','b']].values[0]
                  for ch in channels]
        
        for coord,color in zip(coords,colors):
            brain.add_foci(coord,hemi='lh', 
                           color=color, alpha=1, 
                           scale_factor=0.7,
                           coords_as_verts=False)
                 
    # viz it
    brain.show_view(distance=0.3)
    brain.show_view(row=1, elevation=130, distance=0.28)
    
    img = brain.screenshot()
    brain.close()
        
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f'{title}\n(N = {nchan})')
    
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/{band}-rvals-syntax-probability-MAX.svg')

# %% correlations between coefficients of all features
# yeo-johnson transform
all_coefs = df_band.pivot(columns='feature', values='coef', index=['subject', 'ch_name'])
all_coefs_yeo = pd.concat([pd.Series(scipy.stats.yeojohnson(all_coefs[ft].values)[0], name=ft) for ft in all_coefs.columns.values],axis=1)

figi,axi=plt.subplots(ncols=4,sharex=True,sharey=True, figsize=(20,7.5))
for ax,ft in zip(axi, all_coefs.columns.values):
    
    ax.hist(all_coefs[ft].values, bins=np.linspace(-0.004, 0.01, 30), alpha=0.5)
    ax.hist(all_coefs_yeo[ft].values, bins=np.linspace(-0.004, 0.01, 30), alpha=0.5)
    
    nr_of_zeros = sum(all_coefs[ft].values == 0)
    yeo_zeros = sum(all_coefs_yeo[ft].values == 0)
    
    if (nr_of_zeros == 0)&(yeo_zeros == 0):
        ax.set_title(f'{ft}\nNzero={nr_of_zeros}')
    else:
        ax.set_title(f'{ft}\nNzero={nr_of_zeros}/{yeo_zeros}')
    ax.set_xlabel('Coefficient')
    ax.set_ylabel('Count')
    
    
ax.legend(['raw coefs', 'yeo-transformed coefs'],loc='upper left', frameon=False)
plt.tight_layout()
sns.despine()
figi.savefig(f'{FIG_PATH}/{band}-coef-yeo-hist.svg')

#%% correlations
def get_corr_pvalue(x,y):
    return scipy.stats.pearsonr(x,y)[1]

coef_corr = all_coefs_yeo.corr()
pvals = all_coefs_yeo.corr(method=get_corr_pvalue)

annots = coef_corr.copy()

for rowix,(ftname,feat_row) in enumerate(coef_corr.iterrows()):
    for colix,feat in enumerate(feat_row):
        annots.iloc[rowix,colix] = f'{np.round(coef_corr.iloc[rowix,colix],3)}\np={np.round(pvals.iloc[rowix,colix],3)}'
        
mask = np.triu(np.ones_like(coef_corr, dtype=bool))

fig,ax = plt.subplots(figsize=(7.5,7.5))
heat = sns.heatmap(coef_corr, vmin=-1, vmax=1, center = 0,
                 cmap = 'coolwarm', #sns.diverging_palette(220,20, n=200),
                 square = True,
                 annot = True,
                 ax = ax,
                 mask = mask,
                 linewidths=.5,
                 cbar = True,
                 fmt='.2f',
                 cbar_kws = {'shrink':.5})

# Update the heatmap labels with correlation coefficients and p-values
for i in range(coef_corr.shape[0]):
    for j in range(coef_corr.shape[1]):
        if i >= j:
            continue
        corr = '{:f}'.format(coef_corr.iloc[i, j]),
        pval = pvals.iloc[i, j]
    
        ax.text(i+0.5, j+0.7, f'(p={np.round(pval,3)})', ha='center', va='center', fontsize=14, color='black')


for item in heat.get_xticklabels():
    item.set_rotation(45)
    
for item in heat.get_yticklabels():
    item.set_rotation(45)
    
plt.tight_layout()
#ax.set_title("Pearson's R between coefficients")
fig.savefig(f'{FIG_PATH}/{band}-coef-correlations.svg')

# %% Visualize the relationships per effect
all_tvals = df_band.pivot(columns='feature', values='tvalue', index=['subject', 'ch_name'])

fig,axes=plt.subplots(ncols=3, nrows=2,figsize=(15,7.5), sharex=True, sharey=True)
ax=axes.flat

ax_ix=0
used = []
for x_ft in coef_corr.columns.values:
    for y_ft in coef_corr.columns.values:
        if x_ft == y_ft:
            continue
        elif sorted([x_ft,y_ft]) in used:
            continue
        else:

            ax[ax_ix].scatter(all_coefs_yeo[x_ft],all_coefs_yeo[y_ft], 
                              linewidth=2, marker='x',s=60,alpha=0.5,
                              color=sns.color_palette('colorblind')[3])
            ax[ax_ix].set_xlabel(x_ft)
            ax[ax_ix].set_ylabel(y_ft)
            ax[ax_ix].axhline(0, lw=2, ls='--',zorder=0, color='grey')
            ax[ax_ix].axvline(0, lw=2, ls='--',zorder=0, color='grey')
            
            p_ = pvals.loc[x_ft,y_ft]
            c_ = coef_corr.loc[x_ft,y_ft]
            
            if p_ < 0.001:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}***')
            elif p_ < 0.01:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}**')
            elif p_ <= 0.05:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}*')

            else:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}')
            used.append(sorted([x_ft, y_ft]))
            ax_ix += 1 
            
sns.despine()
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/{band}-coef-correlations-scatter.svg')  

# %% only the electrodes that have one or more significantly contributing features
# yeo-johnson transform
signi_chans = []
for ix, ch in df_band.iterrows():
    if ch['tvalue'] > 0 and ch['pvalue_max'] <= 0.05:
        sub = ch['subject']
        ch_ = ch['ch_name']
        
        if (sub,ch_) in signi_chans:
            continue
        else:
            signi_chans.append((sub,ch_))
            
signi_idx = []
for sub,ch in signi_chans:
    idx = np.where((df_band['subject'] == sub)&(df_band['ch_name'] == ch))[0]
    if len(idx) > 0:
        for i in idx:
            signi_idx.append(i)

df_sub = df_band.iloc[np.array(signi_idx)]
all_coefs = df_sub.pivot(columns='feature', values='coef', index=['subject', 'ch_name'])
all_coefs_yeo = pd.concat([pd.Series(scipy.stats.yeojohnson(all_coefs[ft].values)[0], name=ft) for ft in all_coefs.columns.values],axis=1)

figi,axi=plt.subplots(ncols=4,sharex=True,sharey=True, figsize=(20,7.5))
for ax,ft in zip(axi, all_coefs.columns.values):
    
    ax.hist(all_coefs[ft].values, bins=np.linspace(-0.004, 0.01, 30), alpha=0.5)
    ax.hist(all_coefs_yeo[ft].values, bins=np.linspace(-0.004, 0.01, 30), alpha=0.5)
    
    nr_of_zeros = sum(all_coefs[ft].values == 0)
    yeo_zeros = sum(all_coefs_yeo[ft].values == 0)
    
    if (nr_of_zeros == 0)&(yeo_zeros == 0):
        ax.set_title(f'{ft}\nNzero={nr_of_zeros}')
    else:
        ax.set_title(f'{ft}\nNzero={nr_of_zeros}/{yeo_zeros}')
    ax.set_xlabel('Coefficient')
    ax.set_ylabel('Count')
    
    
ax.legend(['raw coefs', 'yeo-transformed coefs'],loc='upper left', frameon=False)
plt.tight_layout()
sns.despine()
#figi.savefig(f'{FIG_PATH}/{band}-coef-yeo-hist-MAX.svg')

#%% correlations
def get_corr_pvalue(x,y):
    return scipy.stats.pearsonr(x,y)[1]

coef_corr = all_coefs_yeo.corr()
pvals = all_coefs_yeo.corr(method=get_corr_pvalue)

annots = coef_corr.copy()

for rowix,(ftname,feat_row) in enumerate(coef_corr.iterrows()):
    for colix,feat in enumerate(feat_row):
        annots.iloc[rowix,colix] = f'{np.round(coef_corr.iloc[rowix,colix],3)}\np={np.round(pvals.iloc[rowix,colix],3)}'
        
mask = np.triu(np.ones_like(coef_corr, dtype=bool))

fig,ax = plt.subplots(figsize=(7.5,7.5))
heat = sns.heatmap(coef_corr, vmin=-1, vmax=1, center = 0,
                 cmap = 'coolwarm', #sns.diverging_palette(220,20, n=200),
                 square = True,
                 annot = True,
                 ax = ax,
                 mask = mask,
                 linewidths=.5,
                 cbar = True,
                 fmt='.2f',
                 cbar_kws = {'shrink':.5})

# Update the heatmap labels with correlation coefficients and p-values
for i in range(coef_corr.shape[0]):
    for j in range(coef_corr.shape[1]):
        if i >= j:
            continue
        corr = '{:f}'.format(coef_corr.iloc[i, j]),
        pval = pvals.iloc[i, j]
    
        ax.text(i+0.5, j+0.7, f'(p={np.round(pval,3)})', ha='center', va='center', fontsize=14, color='black')


for item in heat.get_xticklabels():
    item.set_rotation(45)
    
for item in heat.get_yticklabels():
    item.set_rotation(45)
    
plt.tight_layout()
ax.set_title("Pearson's R between coefficients")
fig.savefig(f'{FIG_PATH}/{band}-coef-correlations-MAX.svg')

# %% Visualize the relationships per effect
all_tvals = df_band.pivot(columns='feature', values='tvalue', index=['subject', 'ch_name'])

fig,axes=plt.subplots(ncols=3, nrows=2,figsize=(15,7.5), sharex=True, sharey=True)
ax=axes.flat

ax_ix=0
used = []
for x_ft in coef_corr.columns.values:
    for y_ft in coef_corr.columns.values:
        if x_ft == y_ft:
            continue
        elif sorted([x_ft,y_ft]) in used:
            continue
        else:

            ax[ax_ix].scatter(all_coefs_yeo[x_ft],all_coefs_yeo[y_ft], 
                              linewidth=2, marker='x',s=60,alpha=0.5,
                              color=sns.color_palette('colorblind')[3])
            ax[ax_ix].set_xlabel(x_ft)
            ax[ax_ix].set_ylabel(y_ft)
            ax[ax_ix].axhline(0, lw=2, ls='--',zorder=0, color='grey')
            ax[ax_ix].axvline(0, lw=2, ls='--',zorder=0, color='grey')
            
            p_ = pvals.loc[x_ft,y_ft]
            c_ = coef_corr.loc[x_ft,y_ft]
            
            if p_ < 0.001:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}***')
            elif p_ < 0.01:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}**')
            elif p_ <= 0.05:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}*')

            else:
                ax[ax_ix].set_title(f'{x_ft}/{y_ft}\nr={np.round(c_,3)}')
            used.append(sorted([x_ft, y_ft]))
            ax_ix += 1 
            
sns.despine()
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/{band}-coef-correlations-scatter-MAX.svg')  


#%% The relationship between the r-value of the null model, the coefficient, and the t-value
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')

# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['coef'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
  
# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band['coef'].values]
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

# first, we plot the values raw.
fig,axes=plt.subplots(ncols=5, figsize=(20,7.5), width_ratios=[1,1,1,1,0.07])

for ax,feature in zip(axes,['surprisal', 'entropy', 'bottomup', 'topdown']):

    ax.axhline(0, color='gray', lw=1, ls='--', zorder=0)
    #ax.set_xscale('log')
    ax.set_ylim(-50.5, 32)
    
    if feature == 'surprisal':
        legend_elements = [Line2D([0],[0], color='w', markeredgecolor='k', marker='x',label='*', markersize=10, linewidth=2),
                           Line2D([0],[0], color='w', markeredgecolor='k', marker='+', label='N.S.', markersize=10, linewidth=2)]
        ax.legend(handles=legend_elements, frameon=False, loc='lower left')
    else:
        ax.yaxis.set_visible(False)
        
    for subject in SUBJECTS:
        
        coefs = df_band.loc[(df_band['feature'] == feature)&(df_band['subject']==subject)]
        
        for ch_name in coefs['ch_name'].unique():
            p = coefs.loc[coefs['ch_name']==ch_name, 'pvalue_max'].values
            
            if p > 0.05:
                size=60
                alpha=1
                marker='+'
                width=1
                
            else:
                size=70
                width=2
                alpha=1
                marker='x'
                
            t = coefs.loc[coefs['ch_name']==ch_name, 'tvalue'].values
            c = coefs.loc[coefs['ch_name']==ch_name, 'coef'].values
            r = r_base.loc[(r_base['subject']==subject)&(r_base['ch_name']==ch_name),'rvalue'].values #raw_means.loc[(raw_means['subject']==subject)&(raw_means['ch_name']==ch_name), 'r_mean'].values
            
            ax.scatter(r, t, marker=marker, s=size, linewidths=width, color=colordict[c[0]],alpha=alpha)

    ax.set_xlabel('R$^{2}$-value\nof base model')
    ax.set_ylabel('t-value')
    ax.set_title(feature)
    
plt.colorbar(sm, cax=axes[-1], label='Coef. (a.u.)', shrink=0.5)
plt.tight_layout()
sns.despine()

fig.savefig(f'{FIG_PATH}/{band}-rval-coef-tval-relationship-RAW.svg')

# %% all yeo johnson transformed
# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['c_yeo'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic')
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

fig,axes=plt.subplots(ncols=5, figsize=(20,7.5), width_ratios=[1,1,1,1,0.07])

for ax,feature in zip(axes,['surprisal', 'entropy', 'bottomup', 'topdown']):

    ax.axhline(0, color='gray', lw=1, ls='--', zorder=0)
    #ax.set_xscale('log')
    ax.set_ylim(-50.5, 32)
    
    if feature == 'surprisal':
        legend_elements = [Line2D([0],[0], color='w', markeredgecolor='k', marker='x',label='*', markersize=10, linewidth=2),
                           Line2D([0],[0], color='w', markeredgecolor='k', marker='+', label='N.S.', markersize=10, linewidth=2)]
        ax.legend(handles=legend_elements, frameon=False, loc='lower left')
    else:
        ax.yaxis.set_visible(False)
        
    for subject in SUBJECTS:
        
        coefs = df_band.loc[(df_band['feature'] == feature)&(df_band['subject']==subject)]
        
        for ch_name in coefs['ch_name'].unique():
            p = coefs.loc[coefs['ch_name']==ch_name, 'pvalue_max'].values
            
            if p > 0.05:
                size=60
                alpha=1
                marker='+'
                width=1
                
            else:
                size=70
                width=2
                alpha=1
                marker='x'
                
            t = coefs.loc[coefs['ch_name']==ch_name, 't_yeo'].values
            c = coefs.loc[coefs['ch_name']==ch_name, 'c_yeo'].values
            r = r_base.loc[(r_base['subject']==subject)&(r_base['ch_name']==ch_name),'r_yeo'].values #raw_means.loc[(raw_means['subject']==subject)&(raw_means['ch_name']==ch_name), 'r_mean'].values
            
            ax.scatter(r, t, marker=marker, s=size, linewidths=width, color=colordict[c[0]],alpha=alpha)

    ax.set_xlabel('R$^{2}$-value\nof base model')
    ax.set_ylabel('t-value')
    ax.set_title(feature)
    
plt.colorbar(sm, cax=axes[-1], label='Coef. (a.u.)', shrink=0.5)
plt.tight_layout()
sns.despine()

fig.savefig(f'{FIG_PATH}/{band}-rval-coef-tval-relationship-YEO.svg')

# %% Reveresd plot: colors are the t-values, with coefficients on y
# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['t_yeo'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
  
# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band['t_yeo'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

fig,axes=plt.subplots(ncols=5, figsize=(20,7.5), width_ratios=[1,1,1,1,0.07])

for ax,feature in zip(axes,['surprisal', 'entropy', 'bottomup', 'topdown']):

    ax.axhline(0, color='gray', lw=1, ls='--', zorder=0)
    #ax.set_xscale('log')
    ax.set_ylim(-0.004, 0.005)
    
    if feature == 'surprisal':
        legend_elements = [Line2D([0],[0], color='w', markeredgecolor='k', marker='x',label='*', markersize=10, linewidth=2),
                           Line2D([0],[0], color='w', markeredgecolor='k', marker='+', label='N.S.', markersize=10, linewidth=2)]
        ax.legend(handles=legend_elements, frameon=False, loc='lower left')
    else:
        ax.yaxis.set_visible(False)
        
    for subject in SUBJECTS:
        
        coefs = df_band.loc[(df_band['feature'] == feature)&(df_band['subject']==subject)]
        
        for ch_name in coefs['ch_name'].unique():
            p = coefs.loc[coefs['ch_name']==ch_name, 'pvalue_max'].values
            
            if p > 0.05:
                size=60
                alpha=1
                marker='+'
                width=1
                
            else:
                size=70
                width=2
                alpha=1
                marker='x'
                
            t = coefs.loc[coefs['ch_name']==ch_name, 't_yeo'].values
            c = coefs.loc[coefs['ch_name']==ch_name, 'c_yeo'].values
            r = r_base.loc[(r_base['subject']==subject)&(r_base['ch_name']==ch_name),'r_yeo'].values #raw_means.loc[(raw_means['subject']==subject)&(raw_means['ch_name']==ch_name), 'r_mean'].values
            
            ax.scatter(r, c, marker=marker, s=size, linewidths=width, color=colordict[t[0]],alpha=alpha)

    ax.set_xlabel('R$^{2}$-value\nof base model')
    ax.set_ylabel('Coef. (a.u.)')
    ax.set_title(feature)
    
plt.colorbar(sm, cax=axes[-1], label='T-value', shrink=0.5)
plt.tight_layout()
sns.despine()

fig.savefig(f'{FIG_PATH}/{band}-rval-coef-tval-relationship-YEO-Reversed.svg')

# %% Yeo Johnson transformed correlation analysis
for feature in ['surprisal', 'entropy', 'bottomup', 'topdown']:
    
    allc = df_band.loc[df_band['feature']==feature, 'c_yeo'].values
    allt = df_band.loc[df_band['feature']==feature, 't_yeo'].values
        
    allr = []
    for subject in SUBJECTS:
        for ch_name in df_band.loc[df_band['subject']==subject,'ch_name'].unique():
            allr.append(r_base.loc[(r_base['subject']==subject)&
                                   (r_base['ch_name']==ch_name),'r_yeo'].values[0])
    
    allr = np.asarray(allr)
    
    cr = scipy.stats.pearsonr(allc, allr)
    tr = scipy.stats.pearsonr(allt, allr)
    print(feature, 'total')
    print(f'c/r corr: Rho = {np.round(cr.statistic,3)}, p = {np.round(cr.pvalue,10)}')
    print(f't/r corr: Rho = {np.round(tr.statistic,3)}, p = {np.round(tr.pvalue,10)}') 

print()
print('split analysis')
for feature in ['surprisal', 'entropy', 'bottomup', 'topdown']:
    # correlation for negative and positive coefficients
    # negative first
    allc = df_band.loc[(df_band['feature']==feature)&(df_band['coef'] < 0), 'c_yeo'].values
    allt = df_band.loc[(df_band['feature']==feature)&(df_band['coef'] < 0), 't_yeo'].values
        
    allr = []
    for subject in SUBJECTS:
        for ch_name in df_band.loc[(df_band['subject']==subject)&
                                   (df_band['feature']==feature)&
                                   (df_band['coef'] < 0),'ch_name'].unique():
            allr.append(r_base.loc[(r_base['subject']==subject)&
                                   (r_base['ch_name']==ch_name),'r_yeo'].values[0])
    
    allr = np.asarray(allr)
    
    cr = scipy.stats.pearsonr(allc, allr)
    tr = scipy.stats.pearsonr(allt, allr)
    
    print(feature, 'negative coefficients')
    print(f'c/r corr: Rho = {np.round(cr.statistic,3)}, p = {np.round(cr.pvalue*2,10)}')
    print(f't/r corr: Rho = {np.round(tr.statistic,3)}, p = {np.round(tr.pvalue*2,10)}') 
        
    # positive
    allc = df_band.loc[(df_band['feature']==feature)&(df_band['coef'] > 0), 'c_yeo'].values
    allt = df_band.loc[(df_band['feature']==feature)&(df_band['coef'] > 0), 't_yeo'].values
        
    allr = []
    for subject in SUBJECTS:
        for ch_name in df_band.loc[(df_band['subject']==subject)&
                                   (df_band['feature']==feature)&
                                   (df_band['coef'] > 0),'ch_name'].unique():
            allr.append(r_base.loc[(r_base['subject']==subject)&
                                   (r_base['ch_name']==ch_name),'r_yeo'].values[0])
    
    allr = np.asarray(allr)
    
    cr = scipy.stats.pearsonr(allc, allr)
    tr = scipy.stats.pearsonr(allt, allr)
    
    print(feature, 'positive coefficients')
    print(f'c/r corr: Rho = {np.round(cr.statistic,3)}, p = {np.round(cr.pvalue*2,10)}')
    print(f't/r corr: Rho = {np.round(tr.statistic,3)}, p = {np.round(tr.pvalue*2,10)}') 
    print()
    
# %% absolute values
# we choose 97.5% of the data as the cutoff for the colors
# since there are some extreme values
vlim = np.percentile(df_band['coef'], 97.5)
  
# define color mapping 
# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
  
# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band['coef'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

fig,axes=plt.subplots(ncols=5, figsize=(20,7.5), width_ratios=[1,1,1,1,0.07])

# normalize the r-values to avoid negatives
r_base = raw_rvals.loc[raw_rvals['model']=='main_null']
r_base['r_minmax'] = sklearn.preprocessing.minmax_scale(r_base['rvalue'])
r_base['r_yeo'] = scipy.stats.yeojohnson(r_base['rvalue'])[0]

for ax,feature in zip(axes,['surprisal', 'entropy', 'bottomup', 'topdown']):

    ax.axhline(0, color='gray', lw=1, ls='--', zorder=0)
    #ax.set_ylim(0.00299, 50.2)
    ax.set_ylim(-0.001, 50.2)

    if feature == 'surprisal':
        legend_elements = [Line2D([0],[0], color='w', markeredgecolor='k', marker='x',label='*', markersize=10, linewidth=2),
                           Line2D([0],[0], color='w', markeredgecolor='k', marker='+', label='N.S.', markersize=10, linewidth=2)]
        ax.legend(handles=legend_elements, frameon=False, loc='upper right') #'lower left'
    else:
        ax.yaxis.set_visible(False)
        
    for subject in SUBJECTS:
        
        coefs = df_band.loc[(df_band['feature'] == feature)&(df_band['subject']==subject)]
        
        for ch_name in coefs['ch_name'].unique():
            p = coefs.loc[coefs['ch_name']==ch_name, 'pvalue'].values
            
            if p > 0.05:
                size=60
                alpha=1
                marker='+'
                width=1
                
            else:
                size=70
                width=2
                alpha=1
                marker='x'
                
            t = np.abs(coefs.loc[coefs['ch_name']==ch_name, 'tvalue'].values)
            c = coefs.loc[coefs['ch_name']==ch_name, 'coef'].values
            r = r_base.loc[(r_base['subject']==subject)&(r_base['ch_name']==ch_name),'r_yeo'].values #raw_means.loc[(raw_means['subject']==subject)&(raw_means['ch_name']==ch_name), 'r_mean'].values
            
            ax.scatter(r, t, marker=marker, s=size, linewidths=width, color=colordict[c[0]],alpha=alpha)

    ax.set_xscale('log')
    #ax.set_yscale('log')
    ax.set_xlabel('Normalized R$^{2}$-value\nof base model')
    ax.set_ylabel('Absolute t-value')
    ax.set_title(feature)
    
plt.colorbar(sm, cax=axes[-1], label='Coef. (a.u.)', shrink=0.5)
plt.tight_layout()
sns.despine()

fig.savefig(f'{FIG_PATH}/{band}-rval-coef-tval-relationship-log-coef-ABSVAL.svg') # log-ABSVAL.svg

