# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 16:36:22 2025

@author: slaats
"""
import os
import pandas as pd

# change these paths to where you want to store the data
# and the annotations
DATA_PATH = 'C:/Users/slaats/Documents/data/ds003688'        
STIM_PATH = './stimuli'
LOG_PATH = './logs'
FIG_PATH = './figures'
RES_PATH = './results'

ALL_PARTICIPANTS = pd.read_csv(f'{DATA_PATH}/participants.tsv', sep='\t')
SUBJECTS = ALL_PARTICIPANTS.loc[(ALL_PARTICIPANTS['age']>=18) &
                                (ALL_PARTICIPANTS['handedness']=='R') &
                                (ALL_PARTICIPANTS['iEEG_hemisphere']=='L') &
                                (ALL_PARTICIPANTS['language_dominance']=='L'),
                                'participant_id'].values

FEATURES = {"main_null":["envelope","onset","wf"],
            "main_surprisal":["envelope","onset","wf","surprisal"],
            "main_entropy":["envelope","onset","wf","entropy"],
            "main_distributional":["envelope","onset","wf","surprisal","entropy"],
            "main_topdown":["envelope","onset","wf","topdown"],
            "main_bottomup":["envelope","onset","wf","bottomup"],
            "main_topdown_bottomup":["envelope","onset","wf","bottomup","topdown"],
            "main_surprisal_topdown":["envelope","onset","wf","surprisal","topdown"],
            "main_surprisal_bottomup":["envelope","onset","wf","surprisal","bottomup"],
            "main_surprisal_topdown_bottomup":["envelope","onset","wf","surprisal","bottomup","topdown"],
            "main_entropy_topdown":["envelope","onset","wf","entropy","topdown"],
            "main_entropy_bottomup":["envelope","onset","wf","entropy","bottomup"],
            "main_entropy_topdown_bottomup":["envelope","onset","wf","entropy","bottomup","topdown"],
            "main_distributional_topdown":["envelope","onset","wf","surprisal","entropy","topdown"],
            "main_distributional_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup"],
            "main_distributional_topdown_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup","topdown"]
            }

FEATURES_SPLIT = {
    }