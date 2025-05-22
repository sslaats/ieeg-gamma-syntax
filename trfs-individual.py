# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 15:52:52 2025

@author: slaats
"""
import os
import pickle
import mne
from ieeg import TRF
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from utils import FEATURES

# %% open participants
participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')]

# %% settings
band = 'theta'
model = 'main_distributional_topdown_bottomup'

resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/lambda-error'
#resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/'

# %% plot all
# loop
for subject in suitable.participant_id:
        
    if subject == 'sub-09':
        continue
    
    ppdir = f'{resultsdir}/{subject}'
    
    fname = f'{ppdir}/{subject}-{band}-{model}-mae-TRF.pkl'
    
    try:
        with open(fname, 'rb') as f:
            TRF_model = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: {model} in {band} band does not exist')
        continue
        
    alpha = np.load(f'{ppdir}/{subject}-{band}-{model}-mae-alpha.npy')
    
    fig = TRF_model.plot_all()  
    plt.suptitle(f'{subject}, {band} (lambda: {alpha}')
    fig.savefig(f'{resultsdir}/{subject}-TRF-{band}-{model}.png')