# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 17:02:53 2025

@author: slaats
"""
import pandas as pd
import numpy as np
from ieegTRFs.config import *

import matplotlib.pyplot as plt
import seaborn as sns
import mne

# %% load the surface info
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

#%%

lims = {'delta': 0.01,
        'nelson-gamma': 0.005,
        'theta': 0.005}

for band in ['delta','nelson-gamma','theta']:
    
    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    fig,ax=plt.subplots(ncols=len(feats), figsize=(6,2), sharex=True, sharey=True)
    
    for ix,feature in enumerate(feats):
        
        # get the significant positive electrodes
        signi = df_band.loc[(df_band['feature'] == feature)&(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
        
        print(band, feature, len(signi), np.max(signi['coef']), np.std(signi['coef']))
        
        if ix > 0:
            ax[ix].get_yaxis().set_visible(False)
        ax[ix].hist(signi['coef'], bins=np.linspace(0, lims[band], 20), color='royalblue')
        ax[ix].set_xlabel('Coef. (a.u.)')
        ax[ix].set_ylabel('# electrodes')
        ax[ix].set_title(f'{feature}\n(N = {len(signi)})')
        
    sns.despine()
    plt.tight_layout()
    
# %% loop
for band in ['delta', 'nelson-gamma', 'theta']:

    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name']
    
    signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
    
    features_per_channel = {}
    for channel in signi['unique_ch_id'].unique():
        ch_data = signi.loc[signi['unique_ch_id'] == channel]
        features_per_channel[channel] = ch_data['feature'].values
    
    # how many channels are unique to one feature?
    total_chs = len(features_per_channel)
    unique_chs = []
    shared_chs = []
    
    for ch,ft in features_per_channel.items():
        if len(ft) == 1:
            unique_chs.append(ch)
        else:
            shared_chs.append(ch)
            
    print('Unique channels: ', len(unique_chs))
    print('Shared channels: ', len(shared_chs))
    
    # syntax only channel
    
    # let's plot the syntax only network
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(1600, 3200),
        title='syntax',
        silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
    
    ch_bottomup = []
    ch_topdown = []
    ch_shared = []
    
    syntax_colors = {'both': 'mediumpurple',
                     'bottomup': 'mediumvioletred',
                     'topdown': 'royalblue'}
    
    fig,ax=plt.subplots(figsize=(3,6))
    for ch,ft in features_per_channel.items():
        if 'surprisal' in ft or 'entropy' in ft:
            continue
        
        if len(ft) == 2:
            ch_shared.append(ch)
            cl = syntax_colors['both']
        else:
            cl = syntax_colors[ft[0]]
            
            if ft[0] == 'topdown':
                ch_topdown.append(ch)
            else:
                ch_bottomup.append(ch)
            
        subject,ch_name = ch.split('_')
        
        elec = electrode_positions[subject]
        vert = elec.loc[elec['ch_name'] == ch_name, 'vert']
        
        brain.add_foci(vert, hemi='lh',
                       color=cl, alpha=1, scale_factor=0.8,
                       coords_as_verts=True)
    
    brain.show_view(row=1, elevation=130)
    img = brain.screenshot()
    brain.close()
    
    ax.imshow(img)
    ax.set_axis_off()
    
    total_n_elec = len(ch_bottomup) + len(ch_topdown) + len(ch_shared)
    ax.set_title(f'Syntactic electrodes ({total_n_elec})\nBottom-up: {len(ch_bottomup)}; top-down: {len(ch_topdown)}; shared: {len(ch_shared)}')
    fig.savefig(f'{FIG_PATH}/{band}-main-unique-syntax.svg')
    
    # now the same for the statistical network
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(1600, 3200),
        title='stats',
        silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
    
    ch_surprisal = []
    ch_entropy = []
    ch_shared = []
    
    stats_colors = {'both': 'orange',
                     'surprisal': 'orangered',
                     'entropy': 'yellow'}
    
    fig,ax=plt.subplots(figsize=(3,6))
    for ch,ft in features_per_channel.items():
        if 'topdown' in ft or 'bottomup' in ft:
            continue
        
        if len(ft) == 2:
            ch_shared.append(ch)
            cl = stats_colors['both']
        else:
            cl = stats_colors[ft[0]]
            if ft[0] == 'entropy':
                ch_entropy.append(ch)
            else:
                ch_surprisal.append(ch)
            
        subject,ch_name = ch.split('_')
        
        elec = electrode_positions[subject]
        vert = elec.loc[elec['ch_name'] == ch_name, 'vert']
        
        brain.add_foci(vert, hemi='lh',
                       color=cl, alpha=1, scale_factor=0.8,
                       coords_as_verts=True)
    
    brain.show_view(row=1, elevation=130)
    img = brain.screenshot()
    brain.close()
    
    ax.imshow(img)
    ax.set_axis_off()
    total_n_elec = len(ch_entropy) + len(ch_surprisal) + len(ch_shared)
    ax.set_title(f'Probabilistic electrodes ({total_n_elec})\nSurprisal: {len(ch_surprisal)}; entropy: {len(ch_entropy)}; shared: {len(ch_shared)}')
    fig.savefig(f'{FIG_PATH}/{band}-main-unique-statistics.svg')

    # and now for the 'pure stats' versus 'pure syntax' and 'shared'
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(1600, 3200),
        title='stats',
        silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
    
    n_chans = {'both':[],
               'probability':[],
               'syntax':[]}
    
    ft_map = {'probability': ['surprisal', 'entropy'],
              'syntax': ['bottomup', 'topdown']}
    
    stats_colors = {'both': 'yellowgreen',
                     'probability': 'orange',
                     'syntax': 'dodgerblue'}
    
    fig,ax=plt.subplots(figsize=(3,6))
    for ch,ft in features_per_channel.items():
    
        types = []
        
        for f in ft:
            if f in ft_map['probability']:
                types.append('probability')
            else:
                types.append('syntax')
        if len(set(types)) == 1:
            cl = stats_colors[types[0]]
            n_chans[types[0]].append(ch)
            
        else:
            cl = stats_colors['both']
            n_chans['both'].append(ch)
            
        subject,ch_name = ch.split('_')
        
        elec = electrode_positions[subject]
        vert = elec.loc[elec['ch_name'] == ch_name, 'vert']
        
        brain.add_foci(vert, hemi='lh',
                       color=cl, alpha=1, scale_factor=0.8,
                       coords_as_verts=True)
    
    brain.show_view(row=1, elevation=130)
    img = brain.screenshot()
    brain.close()
    
    ax.imshow(img)
    ax.set_axis_off()
    total_n_elec = sum([len(chs) for _,chs in n_chans.items()])
    ax.set_title(f'Sensitive electrodes ({total_n_elec})\nSyntax: {len(n_chans["syntax"])}; probability: {len(n_chans["probability"])}; shared: {len(n_chans["both"])}')
    fig.savefig(f'{FIG_PATH}/{band}-main-syntax-statistics.svg')
    
    #  let's look at all possible combinations
    # concatenations
    ft_concat = []
    for ch,ft in features_per_channel.items():
        ft_concat.append(tuple(sorted(ft)))
        
    # a set of features
    possible_combinations = pd.unique(ft_concat)
    
    combicount = {combi:0 for combi in possible_combinations}
    
    for ch,ft in features_per_channel.items():
        combicount[tuple(sorted(ft))] += 1
        
    print(combicount)
    print()
    
        
        
# %% let's look at the number of channels that are unique to each feature
channel_dict = {}

for ft in feats:
    unique_chs = []
    non_unique_chs = []
    
    for ch,features in features_per_channel.items():
        
        if ft in features:
            if len(features) == 1:
                unique_chs.append(ch)
            else:
                
    

# %%
    

signi_topdown = df_band.loc[(df_band['feature'] == 'topdown')&(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
signi_bottomup = df_band.loc[(df_band['feature'] == 'bottomup')&(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
signi_surprisal = df_band.loc[(df_band['feature'] == 'surprisal')&(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
signi_entropy = df_band.loc[(df_band['feature'] == 'entropy')&(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]

ch_topdown = signi_topdown['unique_ch_id']
ch_bottomup = signi_bottomup['unique_ch_id']
ch_surprisal = signi_surprisal['unique_ch_id']
ch_entropy = signi_entropy['unique_ch_id']

# %%
# number of shared channels
total_syntax = np.concatenate([ch_topdown, ch_bottomup])
shared_syntax = set(ch_topdown).intersection(set(ch_bottomup))
unique_syntax = set(total_syntax)

total_stats = np.concatenate([ch_surprisal, ch_entropy])


# print the numbers
print(band)
print(f'Syntax total: {len(total_syntax)}. Syntax shared: {len(shared_syntax)}. Syntax unique (either bottomup or topdown): {len(unique_syntax)}')



# %% 
brain = mne.viz.Brain(
    subject,
    "lh",
    "pial",
    subjects_dir=subjects_dir,
    cortex="classic",
    alpha=1,
    background="white",
    views=['lateral', 'medial'],
    size=(1600, 3200),
    title=subject,
    silhouette=True)


