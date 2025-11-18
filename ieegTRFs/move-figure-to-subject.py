# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 11:50:25 2025

@author: slaats
"""
import os
from ieegTRFs.config import *

files = os.listdir(FIG_PATH)

for subject in SUBJECTS:
    
    if not os.path.isdir(f'{FIG_PATH}/{subject}'):
        os.mkdir(f'{FIG_PATH}/{subject}')
    else:
        
        pass

# %%
for file in files:
    
    if file.startswith('sub'):
        if file.endswith('svg'): # it is a figure
            sub = '-'.join(file.split('-')[:2])
            
            os.replace(f'{FIG_PATH}/{file}', f'{FIG_PATH}/{sub}/{file}')
            

# %%
import shutil

for subject in SUBJECTS:
    
    # locate the original electrode projection file
    src = f'{DATA_PATH}/{subject}/ses-iemu/ieeg/{subject}_ses-iemu_acq-render_photo_ecog_left.jpg'
    dst = f'C:/users/slaats/Documents/project2-ieeg-gamma/electrode-positions/{subject}_ses-iemu_acq-render_photo_ecog_left.jpg'
    
    # copy the file
    shutil.copy(src,dst)