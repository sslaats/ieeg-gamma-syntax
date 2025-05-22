#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 11 10:53:36 2025

@author: slaats
"""
import sys
from config import SUBJECTS

# %% extract the participant
participant = SUBJECTS[int(sys.argv[1])-1]
print(participant)