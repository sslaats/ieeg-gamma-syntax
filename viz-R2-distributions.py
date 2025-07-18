# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import os
import numpy as np
import pandas as pd
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from ieegTRFs.config import *


pd.options.mode.chained_assignment = None

#%% raw phase R2 values
# to do: change the order of operations
# now source space needs to be loaded 3x
SUBJECTS = SUBJECTS[SUBJECTS != 'sub-09']

colors = sns.color_palette('Spectral', n_colors=len(FEATURES.keys()))
rvalscollect = []

phase = True

if phase:
    bands = ['delta-phase', 'theta-phase']
    trftype ='-angles'
else:
    bands = ['delta', 'theta', 'gamma']
    trftype = ''
    
for band in bands:
            
    for i, subject in enumerate(SUBJECTS):
                   
        # loop over the models to get all the reconstruction accuracy values
        for j,(model,features) in enumerate(FEATURES.items()):
                        
            rfname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-R2.npy'
            
            try:
                R_model = np.load(rfname)
            except FileNotFoundError:
                print(f'{subject}: {model} in {band} band does not exist')
                continue
            
            if j == 0:
                # we open a TRF for the info
                with open(f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF{trftype}.pkl','rb') as f:
                    TRF_model = pickle.load(f)
                
                info = TRF_model.info
                del TRF_model
                    
            rvals = R_model.copy()
            
            rvalscollect.append(np.vstack([np.array([band]*len(rvals)), np.array([subject]*len(rvals)), np.array([model]*len(rvals)), np.array(info['ch_names']), np.array(rvals,dtype=float)]))
    
# %% one dataframe
rvalsarray = np.hstack(rvalscollect)
dfrvals = pd.DataFrame(data=rvalsarray.T, columns=['band', 'subject', 'model', 'channel', 'rvalue'])
dfrvals['rvalue'] = pd.to_numeric(dfrvals['rvalue'])

# %% visualize the distributions per participant
for band in bands:
    
    fig,ax=plt.subplots(nrows=len(SUBJECTS),
                        sharex=True,
                        sharey=True,
                        figsize=(5,40))
    
    for ix,participant in enumerate(SUBJECTS):
            
        dt = dfrvals.loc[(dfrvals['band'] == band)&(dfrvals['subject']== participant)]
        
        sns.violinplot(data=dt, x='model', y='rvalue', palette='Spectral', ax=ax[ix])
        ax[ix].set_title(participant)
    
    plt.xticks(rotation=90)
    sns.despine()
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{band}-R2-distributions-raw.svg')
    

            