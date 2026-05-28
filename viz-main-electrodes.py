# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 09:42:27 2025

@author: slaats
"""
import numpy as np
import pandas as pd
import mne

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from ieegTRFs.config import *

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
use_scale=False

# %% 0. plot the skipped channels/used channels
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
skipped = pd.read_csv(f'{RES_PATH}/{band}-rvals-negative-electrodes.csv')

# visualization
brain = mne.viz.Brain(
    'fsaverage',
    "lh",
    "pial",
    cortex='low_contrast',
    subjects_dir=subjects_dir,
    **brain_kwargs)

fig,ax=plt.subplots(figsize=(10,20))

for subject in SUBJECTS:

    # load electrode positions
    electrodes = electrode_df.loc[electrode_df['subject'] == subject]
    df_ft = df_band.loc[(df_band['subject'] == subject) & (df_band['model'] == model)]
  
    sk = skipped.loc[skipped['subject'] == subject]
    
    for used_elec in df_ft['ch_name'].unique():
        
        # get coordinate from surface_infos
        coord = electrodes.loc[(electrodes['subject']==subject)&
                                 (electrodes['ch_name']==used_elec),
                                 ['x','y','z']].values
                                 
        brain.add_foci(coord, hemi='lh', 
                       color='red', alpha=1, 
                       scale_factor=0.2,
                       )
        
    for skip_elec in sk['ch_name'].unique():
         # get coordinate from surface_infos
         coord = electrodes.loc[(electrodes['subject']==subject)&
                                  (electrodes['ch_name']==skip_elec),
                                  ['x','y','z']].values
                                  
         brain.add_foci(coord, hemi='lh', 
                        color='black', alpha=1, 
                        scale_factor=0.2,
                        )
         
# viz it
brain.show_view(row=1, elevation=130)
img = brain.screenshot()
brain.close()

ax.imshow(img)
ax.set_axis_off()
ax.set_title('Electrodes with R2 > 0 (red)')

            
# %% 1. visualize the reconstruction accuracy for the smallest and largest model
# and their difference
title_dict = {'main_null': 'base model',
              'main_distributional_topdown_bottomup': 'full model',
              'difference': 'difference'}
 
rmin = np.min(df_band['rvalue'])
rmax = np.max(df_band['rvalue'])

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
 
df_band = pd.concat([df_band,difdf])
 
difrmin = np.min(difdf['rvalue'])
difrmax = np.max(difdf['rvalue'])
# nelson-gamma -0.003546771814695501 0.012063579004031405

difvlim = difrmax.copy()
difnorm = mcolors.Normalize(vmin=-difvlim, vmax=difvlim)
difsm = plt.cm.ScalarMappable(cmap=cmap, norm=difnorm)
difvalues_for_cmap = [float(t) for t in difdf['rvalue'].values]
difvalues_for_cmap.sort()

# get colors corresponding to values
difcolors = difsm.to_rgba(difvalues_for_cmap)

# create a proper mapping
difcolordict = {t:color for t,color in zip(difvalues_for_cmap,difcolors)}

#%%
# 1a. by-subject-results for the largest and smallest model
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
    brain.show_view(row=1, elevation=130)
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
        
# %% 2. visualize the coefficients effects for each feature

df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
raw_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
  
rmin = np.min(df_band['tvalue'])
rmax = np.max(df_band['tvalue'])
  
# nelson-gamma -49.541954069379685 31.085240717340557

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
            value = df_ft.loc[df_ft['ch_name'] == ch_name, 'tvalue'].values
            
            r = raw_rvals.loc[(raw_rvals['subject'] == subject)&
                              (raw_rvals['ch_name'] == ch_name)]
            
            if np.max(r['rvalue']) < 0:
                # bad electrode
                alpha = 0.8
                scale = 0.1
                color = np.array([0.0, 0.0, 0.0, 1.0])
            
            else:
                color = colordict[value[0]]
                alpha = 1
            
            if use_scale:
                
                # get the reconstruction accuracy of the model
                # that contains all the features which have a significant effect
                fts = df_band.loc[(df_band['subject']==subject)&(df_band['ch_name']==ch_name)&(df_band['coef']>0)&(df_band['pvalue']<=0.05),
                                  'feature'].values
                
                if len(fts) == 0:
                    scale = 0.1
                    color = color = np.array([0.0, 0.0, 0.0, 1.0])
                
                else:
                    for mdl,mdl_fts in FEATURES.items():
                        if sorted(list(fts)) == sorted(mdl_fts):
     
                            # get the r-value of that model
                            rval = r.loc[r['model']==use_mdl]
                            scale = rval * 4
                            
                        else:
                            continue
                    
                
            else:
                # the sensors for which all the models are below zero need to go
                scale = 0.6
                      
            # get coordinate from surface_infos
            coord = electrodes.loc[electrodes['ch_name']==ch_name, ['x', 'y', 'z']].values
                             
            brain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False)
                      
        # viz it
        brain.show_view(row=1, elevation=130)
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
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-rvals-pcoef-electrodes.svg')
       
# %%        
# 2b. All features on fsaverage (figure 6)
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
            pval = df_ft.loc[df_ft['ch_name'] == ch_name, 'pvalue'].values[0]
            
            r = raw_rvals.loc[(raw_rvals['subject'] == subject)&
                              (raw_rvals['ch_name'] == ch_name)]
            
            if pval > 0.05:
                # bad electrode
                alpha = 0.8
                scale = 0.1
                color = 'black' #np.array([0.0, 0.0, 0.0, 1.0])
            
            else:
                color = colordict[value[0]]
                alpha = 1
                
                if use_scale: # use the R-value of the corresponding model to determine sensor size
                    
                    # get the reconstruction accuracy of the model
                    # that contains all the features which have a significant effect
                    # significant values
                    fts = df_band.loc[(df_band['subject']==subject)&(df_band['ch_name']==ch_name)&(df_band['coef']>0)&(df_band['pvalue']<=0.05),
                                      'feature'].values
                    
                    for mdl,mdl_fts in FEATURES.items():
                        
                        # find the model that fits
                        if sorted(list(fts)+FEATURES['main_null']) == sorted(mdl_fts):
     
                            # get the r-value of that model
                            rval = r.loc[r['model']==mdl, 'rvalue'].values
                            scale = abs(1/np.log(rval)) #rval * 40
                            
                        else:
                            continue
                
                else:
                    scale = 0.4
            
            """
            if pval <= 0.05:
                alpha=1
                color=colordict[value[0]] # get color
                    
                if value < 0:
                    scale = 0.4
                else:
                    scale = 0.4
                
            else:
                alpha = 1
                scale = 0.1
                color = 'black'
            
            if len(value) == 0:
                # bad electrode
                continue
            """
            # get coordinate
            coord = electrodes.loc[electrodes['ch_name'] == ch_name, ['x','y', 'z']].values
                    
            fsavbrain.add_foci(coord, hemi='lh', 
                           color=color, alpha=alpha, 
                           scale_factor=scale,
                           coords_as_verts=False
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
plt.tight_layout()

if save: 
    fig.savefig(f'{FIG_PATH}/{band}-rvals-pcoef-electrodes.svg')
    