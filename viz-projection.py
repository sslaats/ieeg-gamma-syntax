# -*- coding: utf-8 -*-
"""
Created on Fri May 22 10:01:04 2026

@author: slaats
"""
from ieegTRFs.config import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from ieegTRFs.utils import _rgb

#%%
use_zoom = False

# using zoom increases speed (a lot)
if use_zoom:
    zooms = dict(translation=5, rigid=5, affine=5, sdr=5)
    t='zoom'
else:
    zooms = None
    t='full'

brain_kwargs = dict(cortex='low_contrast', alpha=0.7, background='white', units='m', size=(800,1600))
for subject in SUBJECTS:
    
    # load the csvs
    try:
        ras = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native.csv')
        ras_pial = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native-pial.csv')
        warped = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-fsaverage-affine-{t}.csv')
        warped_pial = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-fsaverage-affine-pial-{t}.csv')
    
    except:
        print(f'{subject} not compeleted')
        continue
    
    # get the epochs to find the included channels
    # load epochs for the participant to obtain info structure
    fname = f'{DATA_PATH}/derivatives/preprocessed/{subject}-nelson-gamma-epochs.pkl'
    
    try:
        with open(fname, 'rb') as f:
            epochs = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: epochs gamma band does not exist')
        continue
                
    info = epochs.info
    del epochs
    
    ch_names = info.ch_names
    
    # coordinates shape (n_chan, 3)
    fig,ax=plt.subplots(ncols=5, figsize=(15,5))
    plt.suptitle(subject)
    
    # visualize the RAS coordinates
    ras_coords = ras.loc[ras['ch_name'].isin(ch_names), ['x','y','z']].values
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Before Projection', **brain_kwargs)
        
    brain.add_foci(ras_coords, color='blue', scale_factor=0.4)
    img = brain.screenshot()
    brain.close()
    ax[0].imshow(img)
    ax[0].set_title('Before projection')
    ax[0].set_axis_off()
      
    # visualize the pial coordinates
    # plot those too    
    pial_pos = ras_pial.loc[ras_pial['ch_name'].isin(ch_names), ['x','y','z']].values
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir, 
                          views=['lateral', 'medial'], title='After Projection', **brain_kwargs)
    
    brain.add_foci(pial_pos, color='red', scale_factor=0.4)
    img2 = brain.screenshot()
    brain.close()
    
    ax[1].imshow(img2)
    ax[1].set_title('After projection')
    ax[1].set_axis_off()
    
    # visualize the warped 
    warped_coords = warped.loc[warped['ch_name'].isin(ch_names), ['x','y','z']].values
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)
    
    fsavbrain.add_foci(warped_coords, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=False)
    
    img3 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[2].imshow(img3)
    ax[2].set_title('Warped to fsaverage')
    ax[2].set_axis_off()

    # visualize the pial warped
    #%plot the positions
    fpial_pos = warped_pial.loc[warped_pial['ch_name'].isin(ch_names), ['x','y','z']].values
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)

    fsavbrain.add_foci(fpial_pos, hemi='lh', color='red', scale_factor=0.4, coords_as_verts=False)

    img4 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[3].imshow(img4)
    ax[3].set_title('Warped & projected\nto fsaverage')
    ax[3].set_axis_off()

    plt.tight_layout()
    
    # source morph result as well
    verts_df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv')
    verts = verts_df['vert'].values
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)

    fsavbrain.add_foci(verts, hemi='lh', color='yellow', scale_factor=0.4, coords_as_verts=True)
    img5 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[4].imshow(img5)
    ax[4].set_title('Source morph result\n(old solution)')
    ax[4].set_axis_off()
    
    fig.savefig(f'{FIG_PATH}/project-to-fsaverage/{subject}-fsaverage-map-{t}.svg')
    
# %% all sensors onto fsaverage
all_electrodes = []
for subject in SUBJECTS:
    df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-fsaverage-affine-pial-{t}.csv')
    
    # get the info from the preprocessed data to subset the channels
    # load epochs for the participant to obtain info structure
    fname = f'{DATA_PATH}/derivatives/preprocessed/{subject}-nelson-gamma-epochs.pkl'
    
    try:
        with open(fname, 'rb') as f:
            epochs = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: epochs delta band does not exist')
        continue
                
    info = epochs.info
    del epochs
    
    ch_names = info.ch_names  
    df_sub = df.loc[df['ch_name'].isin(ch_names)]
    
    all_electrodes.append(df_sub)

electrode_df = pd.concat(all_electrodes)

brain_kwargs = dict(cortex='low_contrast', alpha=1, background='white', units='m', size=(3200,1600),
                    view_layout='horizontal')

colors = _rgb(electrode_df['x'], electrode_df['y'], electrode_df['z'])
electrode_df['r'] = colors[:,0]
electrode_df['g'] = colors[:,1]
electrode_df['b'] = colors[:,2]
electrode_df.reset_index(inplace=True)

# save this for future use...
electrode_df.to_csv(f'{DATA_PATH}/derivatives/preprocessed/electrodes-locs-affine-rgb.csv')

fsavbrain = mne.viz.Brain('fsaverage', hemi='lh', surf='pial', subjects_dir=subjects_dir,
                      views=['lateral', 'medial'], title='all sensors', **brain_kwargs)

for i,electrode in electrode_df.iterrows():
    loc = electrode[['x', 'y', 'z']].values
    col = electrode[['r', 'g', 'b']].values
    
    fsavbrain.add_foci(loc, hemi='lh', color=col, scale_factor=0.4, coords_as_verts=False)
    
fsavbrain.show_view(row=1,elevation=130) 
img = fsavbrain.screenshot()
fsavbrain.close()
fig,ax=plt.subplots(figsize=(10,5))
ax.imshow(img)
ax.set_axis_off()
#ax.set_title(f'All sensors (N = {len(electrode_df)})', )
    
fig.savefig(f'{FIG_PATH}/project-to-fsaverage/electrodes-affine-pial.svg')
