# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 13:29:56 2026

@author: slaats
"""
import imageio as io

import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.ieeg import load_trf
from ieegTRFs.utils import lag_span
import mne
import seaborn as sns

import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from matplotlib.lines import Line2D
from matplotlib.backends.backend_agg import FigureCanvasAgg

times = lag_span(-0.1, 1.0, 128) / 128

pd.options.mode.chained_assignment = None
import matplotlib.pyplot as plt

feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
band = 'nelson-gamma'
smooth = False # do we want to smooth the signal yes/no? Smooths with 50ms window; Fig 6, otherwise S6
filter_type = 'gaussian'

brain_kwargs=dict(cortex='gainsboro',
                    alpha=1,
                    background="white",
                    views=['lateral'],
                    size=(1600, 1600),
                    silhouette=True,
                    units='m')

# %% both for smoothed and unsmoothed data
plt.rcParams['font.size'] = 22

for smooth in [True, False]: # False
    
    if smooth:
        with open(f'{DATA_PATH}/derivatives/preprocessed/{band}-signi-TRFs-{filter_type}.pkl', 'rb') as f:
            feature_trfs_id = pickle.load(f)
    else:
        with open(f'{DATA_PATH}/derivatives/preprocessed/{band}-signi-TRFs.pkl', 'rb') as f:
            feature_trfs_id = pickle.load(f)
            
    all_coefs = []
    
    # collect all the coefficients
    for feature,trfs in feature_trfs_id.items():
        
        for _, _, _, trf in trfs:
            all_coefs.append(trf.data)
            
    # create the colormap
    all_coefs = np.squeeze(np.hstack(all_coefs))
    vlim = np.percentile(all_coefs, 97.5)

    # Setting up the colormap
    cmap = plt.get_cmap('seismic')
    norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

    # create a scalar mappable
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

    # map coefficients onto the colormap
    values_for_cmap = all_coefs.copy()
    values_for_cmap.sort()

    # get colors corresponding to values
    coef_colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    coef_colordict = {t:color for t,color in zip(values_for_cmap,coef_colors)}
    
    # loop over the features
    for feature in reversed(feats):
        
        frames = []
        
        # create a brain
        brain = mne.viz.Brain(
            'fsaverage',
            "lh",
            "pial",
            title=feature,
            subjects_dir=subjects_dir,
            **brain_kwargs)
        
        # loop over the time-points
        for ix,time in enumerate(times):
            
            fig,ax=plt.subplots(figsize=(15,10),ncols=2, 
                                gridspec_kw={'width_ratios':[1,0.05]})
            
            # now we loop over the sensors
            for sub, ch, loc, trf in feature_trfs_id[feature]:
                
                brain.add_foci(loc, color=coef_colordict[trf.data[:,ix][0]],
                               alpha=1, scale_factor=0.5,
                               coords_as_verts=False)
                
            img = brain.screenshot()
            ax[0].imshow(img)
            ax[0].set_title(f't = {int(np.round(time*1000))} ms')
            ax[0].set_axis_off()
            cbar = plt.colorbar(sm, cax=ax[1],shrink=0.5, label='coef. (a.u.)')
            
            plt.tight_layout() 
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            mat = np.array(canvas.buffer_rgba())
            frames.append(mat)
            plt.close()
        
        brain.close()
        
        # save the frames as separate frames
        if smooth:
            fname = f'{FIG_PATH}/{band}-{feature}-trf-frames-smooth.pkl'
        else:
            fname = f'{FIG_PATH}/{band}-{feature}-trf-frames.pkl'
            
        with open(fname, 'wb') as f:
            pickle.dump(frames, f)
        
        # save the frames as a video
        if smooth:
            io.mimsave(f'{FIG_PATH}/{band}-{feature}-trf-smooth.mp4', frames, format='mp4', fps=7)
        else:
            io.mimsave(f'{FIG_PATH}/{band}-{feature}-trf-raw.mp4', frames, format='mp4', fps=7)
        
    
    