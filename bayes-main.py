# -*- coding: utf-8 -*-
"""
Created on Tue May 27 10:29:56 2025

@author: slaats
"""
import os
import sys
import numpy as np
import pandas as pd
import pickle

import bambi as bmb
import pymc as pm
from pymc import HalfCauchy, Model, Normal, sample
import arviz as az
import scipy.stats as stats

from ieegTRFs.config import *

mode = None
bands = ['delta', 'gamma', 'theta']
band = bands[0] #[int(sys.argv[1])]

df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
lnames = df_rvals['label'].unique()
bayes = dict.fromkeys(lnames)

# loop over the labels
for l in df_rvals['label'].unique():
    
    # subset the data
    # do not include the subjects that did not have sensors in this area
    dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
            
    if len(dt['subject'].unique()) <= 2:
        continue
    
    # fit a bayesian model
    # we use t-distribution because the residuals were heavy tailed
    model = bmb.Model("rvalue ~ surprisal + entropy + bottomup + topdown +\
                      (1 | subject)", 
                      dt,
                      family="t",
                      priors=None,
                      link=None,
                      auto_scale=True,
                      center_predictors=True,
                      categorical = ['surprisal', 'entropy', 'bottomup', 'topdown'])
    
    # fit the model
    idata = model.fit(tune=2000, draws=2000, init='adapt_diag', random_seed=42)
    summary = az.summary(idata, round_to=15)
    
    # gather the data in a dictionary
    bayes[l] = [model, idata, summary]
    
# pickle the dictionary
#  with open(f'{RES_PATH}/{band}-bayes-test.pkl', 'wb') as f:
#     pickle.dump(bayes, f)
        
