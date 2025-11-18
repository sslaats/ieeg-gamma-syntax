# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 11:07:51 2025

@author: slaats
"""
from ieegTRFs.config import *
from mne.bem import make_watershed_bem
import sys

subject = SUBJECTS[int(sys.argv[1])]

bem_model = make_watershed_bem(subject, subjects_dir=subjects_dir)