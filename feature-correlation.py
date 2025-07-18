# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 15:26:43 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
from ieegTRFs.config import *

import matplotlib.pyplot as plt
import seaborn as sns

lexfeat = pd.read_csv(f'{STIM_PATH}/lexicalfeatures.csv')
syntfeat = pd.read_csv(f'{STIM_PATH}/syntacticfeatures.csv')
lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]

# %% plot how the features are related
sns.scatterplot(data=lexfeat, x='surprisal', y='bottomup')
sns.scatterplot(data=lexfeat, x='surprisal', y='topdown')
sns.scatterplot(data=lexfeat, x='surprisal', y='leftcorner')

#%%
sns.scatterplot(data=lexfeat, x='entropy', y='bottomup')
sns.scatterplot(data=lexfeat, x='entropy', y='topdown')
sns.scatterplot(data=lexfeat, x='entropy', y='leftcorner')