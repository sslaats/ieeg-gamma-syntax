# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 13:40:56 2025

@author: slaats
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import itertools
import os

# %% load the features
lexfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')

# add wordorder
syntfeat['wordorder']=np.hstack([np.array(range(1,len(syntfeat.loc[syntfeat['sentence_id']==sent_id])+1)) for sent_id in syntfeat['sentence_id'].unique()])

lexfeat[['wordorder', 'bottomup', 'topdown', 'leftcorner']] = syntfeat[['wordorder', 'bottomup', 'topdown', 'leftcorner']]

predictors = lexfeat.copy()
del lexfeat, syntfeat

# %% remove the unneccesary columns
features = ['wf', 'wordorder','surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner']

included = predictors[features]

total_corr = included.corr()

# Generate a mask for the upper triangle
mask = np.triu(np.ones_like(total_corr, dtype=bool))
sns.set_theme(style='white')
sns.set_context('talk')

fig,ax = plt.subplots(nrows=2, figsize=(11,19),gridspec_kw={'height_ratios': [2, 1]})
heat = sns.heatmap(total_corr, vmin=-1, vmax=1, center = 0,
                 cmap = sns.diverging_palette(220,20, n=200),
                 square=True,
                 annot = True,
                 ax=ax[0],
                 mask=mask,
                 linewidths=.5,
                 cbar=True,
                 cbar_kws={'shrink':.5})

for item in heat.get_xticklabels():
    item.set_rotation(90)

ax[0].set_title("Correlation between predictors")

total_inv = np.linalg.inv(total_corr)

bars = sns.barplot(x=features, y=np.diagonal(total_inv), palette=sns.diverging_palette(20,220, n=200), ax=ax[1])
ax[1].axhline(y=5, xmin=0, xmax=1, linestyle='--')
ax[1].set_title("Variance Inflation Factor")
ax[1].set_ylabel('VIF')
for item in bars.get_xticklabels():
    item.set_rotation(45)
    
sns.despine()
fig.tight_layout()

fig.savefig('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/vif-withleftcorner-wordorder.svg')

print('COMPLETE VIF:', np.diagonal(total_inv))

# %% without leftcorner
features = ['wf', 'wordorder', 'surprisal', 'entropy', 'bottomup', 'topdown']

included = predictors[features]

total_corr = included.corr()

# Generate a mask for the upper triangle
mask = np.triu(np.ones_like(total_corr, dtype=bool))
sns.set_theme(style='white')
sns.set_context('talk')

fig,ax = plt.subplots(nrows=2, figsize=(11,19),gridspec_kw={'height_ratios': [2, 1]})
heat = sns.heatmap(total_corr, vmin=-1, vmax=1, center = 0,
                 cmap = sns.diverging_palette(220,20, n=200),
                 square=True,
                 annot = True,
                 ax=ax[0],
                 mask=mask,
                 linewidths=.5,
                 cbar=True,
                 cbar_kws={'shrink':.5})

for item in heat.get_xticklabels():
    item.set_rotation(90)

ax[0].set_title("Correlation between predictors")

total_inv = np.linalg.inv(total_corr)

bars = sns.barplot(x=features, y=np.diagonal(total_inv), palette=sns.diverging_palette(20,220, n=200), ax=ax[1])
ax[1].axhline(y=5, xmin=0, xmax=1, linestyle='--')
ax[1].set_title("Variance Inflation Factor")
ax[1].set_ylabel('VIF')
for item in bars.get_xticklabels():
    item.set_rotation(45)
    
sns.despine()
fig.tight_layout()

fig.savefig('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/vif-noleftcorner-wordorder.svg')

print('COMPLETE VIF:', np.diagonal(total_inv))