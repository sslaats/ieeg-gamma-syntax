# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 16:36:22 2025

@author: slaats
"""
import os
import pandas as pd

# change these paths to where you want to store the data
# and the annotations
DATA_PATH = 'C:/users/slaats/Documents/data/ds003688/'        
STIM_PATH = './stimuli'
LOG_PATH = './logs'
FIG_PATH = './figures'
RES_PATH = './results'

ALL_PARTICIPANTS = pd.read_csv(f'{DATA_PATH}/participants.tsv', sep='\t')
SUBJECTS = ALL_PARTICIPANTS.loc[(ALL_PARTICIPANTS['age']>=18) &
                                (ALL_PARTICIPANTS['handedness']=='R') &
                                (ALL_PARTICIPANTS['iEEG_hemisphere']=='L') &
                                (ALL_PARTICIPANTS['language_dominance']=='L') &
                                (ALL_PARTICIPANTS['participant_id']!='sub-09'),
                                'participant_id'].values

subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ["SUBJECTS_DIR"] = subjects_dir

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


FEATURES_WO = {"wo_null":["envelope","onset","wf", "wordorder"],
            "wo_surprisal":["envelope","onset","wf", "wordorder","surprisal"],
            "wo_entropy":["envelope","onset","wf", "wordorder","entropy"],
            "wo_distributional":["envelope","onset","wf", "wordorder","surprisal","entropy"],
            "wo_topdown":["envelope","onset","wf", "wordorder","topdown"],
            "wo_bottomup":["envelope","onset","wf", "wordorder","bottomup"],
            "wo_topdown_bottomup":["envelope","onset","wf", "wordorder","bottomup","topdown"],
            "wo_surprisal_topdown":["envelope","onset","wf", "wordorder","surprisal","topdown"],
            "wo_surprisal_bottomup":["envelope","onset","wf", "wordorder","surprisal","bottomup"],
            "wo_surprisal_topdown_bottomup":["envelope","onset","wf", "wordorder","surprisal","bottomup","topdown"],
            "wo_entropy_topdown":["envelope","onset","wf", "wordorder","entropy","topdown"],
            "wo_entropy_bottomup":["envelope","onset","wf", "wordorder","entropy","bottomup"],
            "wo_entropy_topdown_bottomup":["envelope","onset","wf", "wordorder","entropy","bottomup","topdown"],
            "wo_distributional_topdown":["envelope","onset","wf", "wordorder","surprisal","entropy","topdown"],
            "wo_distributional_bottomup":["envelope","onset","wf", "wordorder","surprisal","entropy","bottomup"],
            "wo_distributional_topdown_bottomup":["envelope","onset","wf", "wordorder","surprisal","entropy","bottomup","topdown"]
            }


# we fit all possible split models and evaluate per parcel according to
# the features that contributed to that parcel
# for every model, we also fit the 1000 split features
FEATURES_SPLIT = {  "split_surprisal_topdown":               ["envelope","onset","wf","surprisal","topdown_high_surprisal", "topdown_low_surprisal"],
                    "split_surprisal_bottomup":              ["envelope","onset","wf","surprisal","bottomup_high_surprisal", "bottomup_low_surprisal"],
                    "split_surprisal_topdown_bottomup":      ["envelope","onset","wf","surprisal","topdown", "bottomup_high_surprisal", "bottomup_low_surprisal"],
                    "split_surprisal_bottomup_topdown":      ["envelope","onset","wf","surprisal","bottomup","topdown_high_surprisal", "topdown_low_surprisal"],
                  
                    "split_entropy_topdown":                 ["envelope","onset","wf","entropy","topdown_high_entropy", "topdown_low_entropy"],
                    "split_entropy_bottomup":                ["envelope","onset","wf","entropy","bottomup_high_entropy", "bottomup_low_entropy"],
                    "split_entropy_topdown_bottomup":        ["envelope","onset","wf","entropy","topdown","bottomup_high_entropy", "bottomup_low_entropy"],
                    "split_entropy_bottomup_topdown":        ["envelope","onset","wf","entropy","bottomup", "topdown_high_entropy", "topdown_low_entropy"],
                    
                    "split_distributional_surprisal_topdown": ["envelope","onset","wf","surprisal","entropy","topdown_high_surprisal", "topdown_low_surprisal"],
                    "split_distributional_entropy_topdown":   ["envelope","onset","wf","surprisal","entropy","topdown_high_entropy", "topdown_low_entropy"],
                    "split_distributional_surprisal_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup_high_surprisal", "bottomup_low_surprisal"],
                    "split_distributional_entropy_bottomup":  ["envelope","onset","wf","surprisal","entropy","bottomup_high_entropy", "bottomup_low_entropy"],
                    
                    "split_distributional_bottomup_surprisal_topdown":   ["envelope","onset","wf","surprisal","entropy","bottomup","topdown_high_surprisal", "topdown_low_surprisal"],
                    "split_distributional_bottomup_entropy_topdown":     ["envelope","onset","wf","surprisal","entropy","bottomup","topdown_high_entropy", "topdown_low_entropy"],
                    "split_distributional_topdown_surprisal_bottomup":   ["envelope","onset","wf","surprisal","entropy", "topdown","bottomup_high_surprisal", "bottomup_low_surprisal"],
                    "split_distributional_topdown_entropy_bottomup":     ["envelope","onset","wf","surprisal","entropy", "topdown", "bottomup_high_entropy", "bottomup_low_entropy"],
                    }

FEATURES_SPLIT_REVERSED = { "split_surprisal_topdown_REV":               ["envelope","onset","wf","surprisal","topdown_low_surprisal", "topdown_high_surprisal"],
                            "split_surprisal_bottomup_REV":              ["envelope","onset","wf","surprisal","bottomup_low_surprisal", "bottomup_high_surprisal"],
                            "split_surprisal_topdown_bottomup_REV":      ["envelope","onset","wf","surprisal","topdown", "bottomup_low_surprisal", "bottomup_high_surprisal"],
                            "split_surprisal_bottomup_topdown_REV":      ["envelope","onset","wf","surprisal","bottomup","topdown_low_surprisal", "topdown_high_surprisal"],
                          
                            "split_entropy_topdown_REV":                 ["envelope","onset","wf","entropy","topdown_low_entropy", "topdown_high_entropy"],
                            "split_entropy_bottomup_REV":                ["envelope","onset","wf","entropy","bottomup_low_entropy", "bottomup_high_entropy"],
                            "split_entropy_topdown_bottomup_REV":        ["envelope","onset","wf","entropy","topdown","bottomup_low_entropy", "bottomup_high_entropy"],
                            "split_entropy_bottomup_topdown_REV":        ["envelope","onset","wf","entropy","bottomup", "topdown_low_entropy", "topdown_high_entropy"],
                            
                            "split_distributional_surprisal_topdown_REV": ["envelope","onset","wf","surprisal","entropy","topdown_low_surprisal", "topdown_high_surprisal"],
                            "split_distributional_entropy_topdown_REV":   ["envelope","onset","wf","surprisal","entropy","topdown_low_entropy", "topdown_high_entropy"],
                            "split_distributional_surprisal_bottomup_REV":["envelope","onset","wf","surprisal","entropy","bottomup_low_surprisal", "bottomup_high_surprisal"],
                            "split_distributional_entropy_bottomup_REV":  ["envelope","onset","wf","surprisal","entropy","bottomup_low_entropy", "bottomup_high_entropy"],
                            
                            "split_distributional_bottomup_surprisal_topdown_REV":   ["envelope","onset","wf","surprisal","entropy","bottomup","topdown_low_surprisal", "topdown_high_surprisal"],
                            "split_distributional_bottomup_entropy_topdown_REV":     ["envelope","onset","wf","surprisal","entropy","bottomup","topdown_low_entropy", "topdown_high_entropy"],
                            "split_distributional_topdown_surprisal_bottomup_REV":   ["envelope","onset","wf","surprisal","entropy", "topdown","bottomup_low_surprisal", "bottomup_high_surprisal"],
                            "split_distributional_topdown_entropy_bottomup_REV":     ["envelope","onset","wf","surprisal","entropy", "topdown", "bottomup_low_entropy", "bottomup_high_entropy"],
                            }

# required features from main analysis for split analysis
SPLIT_MAP = {       "split_surprisal_topdown":               ['surprisal', 'topdown'],
                    "split_surprisal_bottomup":              ['surprisal', 'bottomup'],
                    "split_surprisal_topdown_bottomup":      ['surprisal', 'topdown', 'bottomup'],
                    "split_surprisal_bottomup_topdown":      ['surprisal', 'topdown','bottomup'],
                  
                    "split_entropy_topdown":                 ['entropy', 'topdown'],
                    "split_entropy_bottomup":                ['entropy', 'bottomup'],
                    "split_entropy_topdown_bottomup":        ['entropy', 'topdown' ,'bottomup'],
                    "split_entropy_bottomup_topdown":        ['entropy', 'topdown', 'bottomup'],
                    
                    "split_distributional_surprisal_topdown": ["surprisal","entropy","topdown"],
                    "split_distributional_entropy_topdown":   ["surprisal","entropy","topdown"],
                    "split_distributional_surprisal_bottomup":["surprisal","entropy","bottomup"],
                    "split_distributional_entropy_bottomup":  ["surprisal","entropy","bottomup"],
                    
                    "split_distributional_bottomup_surprisal_topdown":   ["surprisal","entropy","bottomup","topdown"],
                    "split_distributional_bottomup_entropy_topdown":     ["surprisal","entropy","bottomup","topdown"],
                    "split_distributional_topdown_surprisal_bottomup":   ["surprisal","entropy","bottomup","topdown"],
                    "split_distributional_topdown_entropy_bottomup":     ["surprisal","entropy","bottomup","topdown"]}


