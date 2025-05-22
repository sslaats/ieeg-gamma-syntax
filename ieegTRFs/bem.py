#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 10:40:09 2025

@author: slaats
"""
import mne
from mne.bem import make_watershed_bem
from config import *

subjects_dir = '{DATA_PATH}/derivatives/freesurfer/subjects'

for subject in SUBJECTS:
    
    try:
        
        bem = make_watershed_bem(subject,
                                     subjects_dir=subjects_dir)
        
    except RuntimeError:
        pass
    
    src = mne.setup_source_space(subject,
                                 spacing='oct6',
                                 subjects_dir=subjects_dir)
    
    src.save(f'{subjects_dir}/{subject}/{subject}-oct6-src.fif')