# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 10:48:26 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib

import mne
from ieegTRFs.config import *

bands = ['nelson-gamma'] #, 'theta''delta', 
parcellation = 'aparc.a2009s'

# %%   
def nearest_vertex(coordinates, vertices):
    """Return index of the vertex 
    in 'vertices' closest to 'coordinates'."""
    dists = np.linalg.norm(vertices - coordinates, axis=1)
    return np.argmin(dists)

#%% 
total_map = []

for subject in SUBJECTS:

    # load the info with electrode positions
    surface_info = mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')
    
    # load the labels 
    labels = mne.read_labels_from_annot(subject,
                                        parc=parcellation,
                                        hemi='lh')
    
    # load the pial surface
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    
    # assign label to sensor
    label_map = {}
    
    for sensor in surface_info['chs']:        
        name = sensor['ch_name']
        
        # location
        coord = sensor['loc'][:3] * 1000
        
        # find the closest vertex
        closest_idx = nearest_vertex(coord, pial_surf[0])
        
        # find label that contains this vertex
        for label in labels:
            
            if closest_idx in label.vertices:
                
                r = label_map.get(name, None)
                
                if r == None:
                    label_map[name] = label.name
                else:
                    print(name)
                    
    map_df = pd.DataFrame.from_dict(label_map, orient='index', columns=['label_name'])
    map_df.reset_index(inplace=True)
    map_df.rename(columns={'index': 'ch_name'}, inplace=True)
    map_df['subject'] = [subject] * len(map_df)
    
    # save it
    map_df.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-ch-to-{parcellation}.csv')
    
    total_map.append(map_df)
    
total_map_df = pd.concat(total_map)
total_map_df.to_csv(f'{DATA_PATH}/derivatives/preprocessed/ch-to-{parcellation}.csv')

# %% let's create a csv with the aparc labels in the output of the electrode results
for band in bands:
    
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    df_band[f'label_{parcellation}'] = np.zeros(len(df_band))
    
    for subject in SUBJECTS:
        
        # load the label mapping
        label_map = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-ch-to-{parcellation}.csv')
        
        for ix, mapping in label_map.iterrows():
            
            df_band.loc[(df_band['subject']==subject)&(df_band['ch_name']==mapping['ch_name']), 
                        f'label_{parcellation}'] = mapping['label_name']
            
    # store this mapping
    df_band.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-R2.csv')
                  
# %% let's look at descriptive stats per parcel
for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-R2.csv')
    
    # groupby aggregate mean std and also the length (how?)
    df_grouped = df_band.groupby(by=['feature', f'label_{parcellation}']).aggregate(coef_mean=pd.NamedAgg('coef', np.mean),
                                                                                    coef_std=pd.NamedAgg('coef', np.std),
                                                                                    coef_median=pd.NamedAgg('coef', np.median),
                                                                                    N=pd.NamedAgg('coef', 'size'))
    df_grouped.reset_index(inplace=True)
    df_grouped.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-means.csv')


 #   for ft in ['surprisal', 'entropy', 'bottomup', 'topdown']:

    
  #  for label in df_band[f'label_{parcellation}'].unique():
# %% visualize it with median or means
band = 'nelson-gamma'
parcellation = 'aparc.a2009s'
metric = 'mean'

df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-means.csv')

labels = mne.read_labels_from_annot('fsaverage',
                                    parc=parcellation,
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)
labelnames = [lbl.name for lbl in labels]

# %% create a brain
import matplotlib.colors as mcolors

# create a colormap
cmap = plt.get_cmap('seismic')

vmin = min(df_band[f'coef_{metric}'])
vmax = max(df_band[f'coef_{metric}'])

if vmax >= abs(vmin):
    vlim = vmax
    
elif abs(vmin) > vmax:
    vlim = abs(vmin)
    
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map the t-values onto the colormap
values_for_cmap = [float(t) for t in df_band[f'coef_{metric}'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}

# create frame
fig,ax=plt.subplots(ncols=5, figsize=(7,3), width_ratios=[1,1,1,1,0.07])

for fix, feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown']):
    sub_df = df_band.loc[df_band['feature'] == feature]
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        'inflated',
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(1600, 3200),
        title=feature,
        silhouette=True)

    brain.add_annotation(parcellation, borders=True, color='white')
    
    for idx,row in sub_df.iterrows():
        labelname = row[f'label_{parcellation}']
        if labelname == '0.0' or labelname == 'Unknown-lh':
            continue
        
        labinfo = labels[labelnames.index(labelname)]
        
        brain.add_label(labinfo, color=colordict[float(row[f'coef_{metric}'])])
    
    brain.show_view(row=1, elevation=130)
    img = brain.screenshot()
    brain.close()
    
    ax[fix].imshow(img)
    ax[fix].set_axis_off()
    ax[fix].set_title(feature, fontdict={'fontsize': 'small'})

# plot colorbar
plt.colorbar(sm, cax=ax[-1], label='coef. (a.u.)', shrink=0.5)

#plt.suptitle(band)
plt.tight_layout()

# %%
from ieegTRFs.ieeg import see_label

see_label(['S_oc_middle_and_Lunatus-lh',
'S_front_inf-lh',
'G_occipital_sup-lh',
'S_postcentral-lh',
'G_oc-temp_med-Parahip-lh',
'G_front_inf-Orbital-lh',
'G_front_middle-lh',
'G_front_sup-lh',
'G_cingul-Post-ventral-lh',
'S_oc_sup_and_transversal-lh',
], atlas=parcellation)


see_label(['G_oc-temp_med-Lingual-lh',
'S_collat_transv_ant-lh',
'S_postcentral-lh',
'G_and_S_cingul-Ant-lh',
'S_occipital_ant-lh',
'G_cingul-Post-ventral-lh',
'G_oc-temp_lat-fusifor-lh',
'G_insular_short-lh',
'G_front_sup-lh',
'S_temporal_sup-lh',
'G_and_S_transv_frontopol-lh',
'G_pariet_inf-Angular-lh',
'S_orbital-H_Shaped-lh',
'Unknown-lh',
'G_temporal_inf-lh',
'G_and_S_occipital_inf-lh',
'G_precentral-lh',
'G_occipital_middle-lh',
'G_temporal_middle-lh',
'G_rectus-lh'], atlas=parcellation)


# %% look at sums

for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-R2.csv')
    
    # best model per area, counted
    for label in df_band[f'label_{parcellation}'].unique():
        
        label_results = df_band.loc[df_band[f'label_{parcellation}'] == label]
        
        model_vals = {}
        
        for best_model in label_results['best_model'].unique():
            
            # per model
            per_model = label_results.loc[label_results['best_model'] == best_model]
            print(label, best_model, len(best_model))
                
# %% significant feature contributions per area, counted
for band in bands:
    
    print(f'\n{band}')
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-R2.csv')
    for feature in ['surprisal', 'entropy', 'bottomup', 'topdown']:
        
        # get the significant features
        featdf = df_band.loc[(df_band['feature'] == feature)&(df_band['pvalue'] <= 0.05)]
        
        print(f'\n{feature}')
        # loop over the labels
        for label in featdf[f'label_{parcellation}'].unique():
            
            signi = featdf.loc[featdf[f'label_{parcellation}'] == label]
            
            if sum(signi['tvalue'] > 0) == 0:
                pos = 0
                neg = len(signi)
            
            else:
                pos = sum(signi['tvalue'] > 0)
                neg = len(signi) - pos
            
            print(f'{label}:\t{pos} positive\t{neg} negative')
            
# %% visualized on fsaverage
all_channel_map = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/ch-to-{parcellation}.csv')
fsaverage_labels = mne.read_labels_from_annot('fsaverage', parcellation, 'lh', surf_name='inflated')
fsaverage_surface = mne.read_surface(os.path.join(subjects_dir, 'fsaverage', 'surf', 'lh.inflated'))

for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-{parcellation}-R2.csv')
    
    # create frame
    fig,ax=plt.subplots(ncols=4, figsize=(11,6), width_ratios=[1,1,1,1])
    
    for fix, feature in enumerate(['surprisal','entropy','bottomup', 'topdown']):
        brain = mne.viz.Brain('fsaverage', 'lh', 'inflated', subjects_dir=subjects_dir,
                              cortex='bone', background="white", views=['lateral', 'medial'],
                              size=(800, 1600),
                              title=feature)
        
        brain.add_annotation('aparc', color='black', borders=1)
    
        # get the significant features
        featdf = df_band.loc[(df_band['feature'] == feature)&(df_band['pvalue'] <= 0.05)]
        
        for label in fsaverage_labels:
            
            # total number of channels
            nchan = len(all_channel_map.loc[all_channel_map['label_name']==label.name])
    
            if nchan == 0:
                # there were no electrodes here
                continue
            
            # number of positive or negative contributions
            signi = featdf.loc[featdf[f'label_{parcellation}'] == label.name]
            
            if sum(signi['tvalue'] > 0) == 0:
                pos = 0
                neg = len(signi)
            
            else:
                pos = sum(signi['tvalue'] > 0)
                neg = len(signi) - pos
            
            com = label.center_of_mass('fsaverage', surf='inflated')
         #   com_coord = fsaverage_surface[0][com]
          #  print(com_coord)
            
        #    brain.add_label(label, color='black', borders=1)
            
            # plot the positive only for now
         #   brain.add_foci(coords=com, coords_as_verts=True, color='red', scale_factor=(pos/nchan)*5, resolution=100)   
            
            brain.add_foci(coords=com+4, coords_as_verts=True, color='blue', scale_factor=(neg/nchan)*5)
    
        # make sure we see ventrotemporal cortex
        brain.show_view(row=1,elevation=130) 
        img = brain.screenshot()
        brain.close()
        
        ax[fix].imshow(img)
        ax[fix].set_axis_off()
        ax[fix].set_title(feature, fontdict={'fontsize': 'large'})
    
    plt.suptitle(f'{band}')
    plt.tight_layout()
        
# %% locate results on the fsaverage surface
    
            
        
        
        
    




