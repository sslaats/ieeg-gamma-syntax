# -*- coding: utf-8 -*-
"""
Created on Wed Apr 16 16:09:28 2025

@author: slaats
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %% suitable participants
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

# remove subject 09
suitable = suitable.iloc[np.where(suitable['participant_id']!='sub-09')]

# %% print participant information
txt = f'In the analysis, we include {len(suitable)} adults ({min(suitable["age"])} \
- {max(suitable["age"])} years old, mean {np.round(np.mean(suitable["age"]), decimals=2)}, sd {np.round(np.std(suitable["age"]), decimals=2)}; \
{len(suitable.loc[suitable["sex"] == "F"])} women).'
    
print(txt)