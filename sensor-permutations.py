# -*- coding: utf-8 -*-
"""
Created on Thu Dec  4 14:36:33 2025

@author: slaats
"""
import numpy as np
import matplotlib.pyplot as plt
from itertools import chain, combinations
from ieegTRFs.stats import two_sided
import math
from ieegTRFs.config import *
import pandas as pd

def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)  # allows duplicate elements
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))

rng = np.random.default_rng()
n_perm = 1000
n_elec = 1377

band = 'nelson-gamma'

# all used vertices for color mapping and indexing
electrode_df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/electrodes-locs-affine-rgb.csv')
plt.rcParams['font.size'] = 22

brain_kwargs = dict(cortex ='gainsboro',
                    alpha=1,
                    background="white",
                    views=['lateral', 'medial'],
                    size=(1600, 3200),
                    silhouette=True,
                    units='m')

# %% number of effects
# THE LIKELIHOOD OF CO-OCCURRENCES given the number of effects
combis = list([tuple(sorted(t)) for t in powerset(['surprisal', 'entropy', 'bottomup', 'topdown'])])
band_combidict = {}

# load the values to find the observed
df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name'] # to correct for some sensors having the same name
signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]

features_per_channel = {}
for channel in df_band['unique_ch_id'].unique():
    ch_data = df_band.loc[df_band['unique_ch_id'] == channel]
    
    # get the significant features
    features_per_channel[channel] = ch_data.loc[(ch_data['coef'] >= 0)
                                                &(ch_data['pvalue'] <= 0.05), 'feature'].values

#%%
#  let's look at all possible combinations
# concatenations
ft_concat = []
for ch,ft in features_per_channel.items():
    ft_concat.append(tuple(sorted(ft)))
    
# a set of features   
combicount = {combi:0 for combi in combis}
combi_channels = {combi:[] for combi in combis}

for ch,ft in features_per_channel.items():
    combicount[tuple(sorted(ft))] += 1
    combi_channels[tuple(sorted(ft))].append(ch)
    
combidict = {}
for combi in combis:
    if len(combi) < 1:
        continue # we skip the invidiual features
                    
    else:
        observed = combicount[combi]
        
        # let's calculate the probability of them co-occurring
        # use the probabilities
        probs = []
        if len(combi) == 1:
            p = observed / n_elec
        
        else:
            for ft in combi:
                prob = observed / n_elec #enumbers['n_total']
                probs.append(prob)
            p = math.prod(probs)
        
        combidict[combi] = {'random': p*100,
                            'observed': observed}
    
band_combidict[band] = combidict
    
# %%find all combinations and their numbers to see if it coincides with the calculations
ft_map = {'surprisal': 0,
          'entropy': 1,
          'bottomup': 2,
          'topdown':3}

n_perm = 100000

band_distributional_combicount = {}
n_total = len(features_per_channel)
perm = np.zeros((n_elec,4))

for ft,idx in ft_map.items():
    
    # number of electrodes for which this feature is positive
    sign_elec = len(df_band.loc[(df_band['feature'] == ft)&
                              (df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)])
    print(ft, sign_elec)
    perm[0:sign_elec,idx]= 1 

# is the total amount of electrodes larger
# or smaller than random given the number of times each feature occurs?
# we permute per column
perms = [np.array([rng.permutation(perm[:,x]) for x in range(0,4)]).T for i in range(0,n_perm)]

# the number of rows that have at least one 1
filt = [np.sum(prm, axis=1) >= 1 for prm in perms]
Ndist = np.sum(np.vstack(filt), axis=1)

# no, it is lower than random
#fig,ax=plt.subplots(figsize=(4,3))
#ax.hist(Ndist)
#ax.axvline(x=n_total, color='red')
#ax.set_xlabel('n electrodes')
#ax.set_ylabel('n observations')

# let's get a p-value
both_pval = two_sided(Ndist, n_total, n_perm)
#ax.set_title(f'{band}: sensitive channels\n(N = {n_total}, p = {np.round(both_pval, 3)})')
#plt.tight_layout()

print('Total N-electrodes given number of times per feature')
print('random:', np.mean(Ndist), np.std(Ndist))
print('observed:', n_total, f'pvalue: {both_pval}')

distributional_combicount = {}
for combi in combis:
    if len(combi) < 1:
        continue
    
    idx = np.array([ft_map[ft] for ft in combi])
    
    # this ensures we are looking at the EXCLUSIVE co-occurrence of features
    # so the sensor does not have any other features that are contributing
    # this corresponds to the way the observed values are counted
    if len(idx) < 4:
        non_idx = np.array([ft_map[ft] for ft in ft_map.keys() if ft not in combi])
        counts = [np.sum(                              
                    (np.sum(prm[:,idx], axis=1) == len(idx))&(np.sum(prm[:,non_idx], axis=1) == 0)
                        ) for prm in perms]
    
    else:
        counts = [np.sum(np.sum(prm[:,idx], axis=1) == len(idx)) for prm in perms]
    
    # now we get the number of rows (electrodes) that have '1' for all of the features
    # and 0 for the rest
    
    distributional_combicount[combi] = counts
    
  #  percentages = (np.array(counts)/n_elec)*100
    
    m = np.mean(counts)
    
    # now we print means and std
    obs = band_combidict[band][combi]["observed"]
    pval = two_sided(np.array(counts), obs, n_perm)
    
    if pval <= 0.05:
        sign = '*'
        
        if m < obs:
            direc = '+'
        elif m > obs:
            direc = '-'
        
    else:
        sign = ''
        direc = ''

    print(f'{", ".join([i for i in combi])}: RAND: m. {np.round(np.mean(counts), decimals=0)}, std. {np.round(np.std(counts), decimals=0)}, OBS: {np.round(obs,2)} (p = {np.round(pval, decimals=4)}), {direc}{sign}')
    band_distributional_combicount[band] = distributional_combicount

    
print()

