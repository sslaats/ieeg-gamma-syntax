# -*- coding: utf-8 -*-
"""
Created on Tue May  6 15:15:44 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import mne

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn import linear_model    

import scipy.stats as stats
from ieegTRFs.config import *

subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ["SUBJECTS_DIR"] = subjects_dir

mode = None

# Reconstruction accuracy visualisation
groupreg = True

if groupreg:
    coeftype = 'g'
    vlim = 10
else:
    coeftype = 'i'
    vlim = 4

labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)
labelnames = [lbl.name for lbl in labels]

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

for band in ['delta-phase', 'theta-phase']:    
    df = pd.read_csv(f'{RES_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-R2.csv')

    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df['tvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    bcol = 'white'
    
    # create frame
    fig,ax=plt.subplots(ncols=5, figsize=(6,3), width_ratios=[1,1,1,1,0.07])

    for fix, feature in enumerate(df['feature'].unique()):
        sub_df = df.loc[df['feature'] == feature]
        brain = mne.viz.Brain(
            "fsaverage",
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex="bone",
            background="white",
            views=['lateral', 'medial'],
            size=(800, 1600),
            title=feature,
            silhouette=True
        )
        
       # brain.add_annotation('HCPMMP1', color='white')
          
        for idx,row in sub_df.iterrows():
            labelname = row['label']
            labinfo = labels[labelnames.index(labelname)]
            
            if labelname == '???-lh':
                # medial wall
                continue
            
            t = float(row['tvalue'])
            pval = float(row['pvalue'])
            nsub = float(row['nsub'])
              
        
            if pval > 0.05:
                alpha = 0.8
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='white', alpha=1, borders=0.5)
                #bcol = False
            else:
                alpha = 1 
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='black', alpha=1, borders=1)
                          
            # make sure we see ventrotemporal cortex
            brain.show_view(row=1,elevation=130) 
            
        img = brain.screenshot()
        ax[fix].imshow(img)
        ax[fix].set_axis_off()
        ax[fix].set_title(feature, fontdict={'fontsize': 'small'})
    
    # plot colorbar
    plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
    
    plt.suptitle(band)
    plt.tight_layout()
    fig.savefig(f'{FIG_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-R2.svg')