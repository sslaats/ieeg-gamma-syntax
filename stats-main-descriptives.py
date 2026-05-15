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

import pickle

# %% load the surface info
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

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
    fig.savefig(f'{FIG_PATH}/{band}-main-rvals-histogram.svg')
    
# %% loop
for band in ['delta', 'nelson-gamma', 'theta']:
    
    with open(f'{RES_PATH}/{band}-descriptives-report.txt', 'w') as logfile:
        
        logfile.write(f'{band}\n')
    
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
                
        logfile.write(f'Unique channels: {len(unique_chs)}\n')
        logfile.write(f'Shared channels: {len(shared_chs)}\n')
        
        # syntax+ channels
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
        ch_syntshared = []
        
        syntax_colors = {'both': 'mediumpurple',
                         'bottomup': 'mediumvioletred',
                         'topdown': 'royalblue'}
        
        fig,ax=plt.subplots(figsize=(3,6))
        for ch,ft in features_per_channel.items():
            
            if 'topdown' in ft and 'bottomup' in ft:
                ch_syntshared.append(ch)
                cl = syntax_colors['both']
                
            elif 'bottomup' in ft:
                ch_bottomup.append(ch)
                cl = syntax_colors['bottomup']
                
            elif 'topdown' in ft:
                ch_topdown.append(ch)
                cl = syntax_colors['topdown']
            else:
                continue # no syntactic feature
                            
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
        
        total_n_elec = len(ch_bottomup) + len(ch_topdown) + len(ch_syntshared)
        ax.set_title(f'Syntactic electrodes (non-exclusive, {total_n_elec})\nBottom-up: {len(ch_bottomup)}; top-down: {len(ch_topdown)}; shared: {len(ch_syntshared)}')
        fig.savefig(f'{FIG_PATH}/{band}-main-syntax+.svg', bbox_inches='tight')
        
        # non-exclusive probability electrodes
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
            if 'surprisal' in ft and 'entropy' in ft:
                ch_shared.append(ch)
                cl = stats_colors['both']
                
            elif 'surprisal' in ft:
                ch_surprisal.append(ch)
                cl = stats_colors['surprisal']
                
            elif 'entropy' in ft:
                ch_entropy.append(ch)
                cl = stats_colors['entropy']
            else:
                continue # no statistical feature
                        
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
        ax.set_title(f'Probabilistic electrodes (non-exclusive, {total_n_elec})\nSurprisal: {len(ch_surprisal)}; entropy: {len(ch_entropy)}; shared: {len(ch_shared)}')
        fig.savefig(f'{FIG_PATH}/{band}-main-statistics+.svg', bbox_inches='tight')
    
        # let us take a look how many of the sensors that are sensitive to top-down are also sensitive to entropy etc
        #ch_entropy, ch_topdown, ch_surprisal, ch_bottomup
        all_topdown = ch_topdown + ch_syntshared
        all_bottomup = ch_bottomup + ch_syntshared
        all_entropy = ch_entropy + ch_shared
        all_surprisal = ch_surprisal + ch_shared
        
        logfile.write(f'Sensitivity combinations of stats and syntax\n')
        logfile.write(f'Topdown/entropy: {len(set(all_topdown).intersection(set(all_entropy)))}\n')
        logfile.write(f'Topdown/surprisal: {len(set(all_topdown).intersection(set(all_surprisal)))}\n')
        logfile.write(f'Bottomup/entropy: {len(set(all_bottomup).intersection(set(all_entropy)))}\n')
        logfile.write(f'Bottomup/surprisal: {len(set(all_bottomup).intersection(set(all_surprisal)))}\n')
        
        # let's see how the participant distribution is
        # individual differences
        # question is: do we see the same participants in both bottom-up and top-down?
        tmpdata = np.zeros((len(SUBJECTS),7))
        indiv = pd.DataFrame(data=tmpdata,
                    columns=['subject','bottom-up', 'top-down', 'syntax', 'surprisal', 'entropy', 'probability'])
        indiv['subject'] = SUBJECTS
        
        # now we do the same for the stats
        # number of electrodes per participant
        for channels,nm in zip([ch_bottomup, ch_topdown, ch_syntshared, ch_surprisal, ch_entropy, ch_shared],
                               ['bottom-up', 'top-down', 'syntax', 'surprisal', 'entropy', 'probability']):
            subs = [ch.split('_')[0] for ch in channels]
            
            for pp in SUBJECTS:
                count = 0
                for ch in subs:
                    if pp == ch:
                        count+=1
                     
                indiv.loc[indiv['subject'] == pp, nm] = count
    
        # save the dataframe
        indiv.to_csv(f'{RES_PATH}/{band}-individualdifferences.csv')    
        
        #  syntax only channel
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
        fig.savefig(f'{FIG_PATH}/{band}-main-unique-syntax.svg', bbox_inches='tight')
        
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
        fig.savefig(f'{FIG_PATH}/{band}-main-unique-statistics.svg', bbox_inches='tight')
    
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
        
        used_verts = []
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
                
            elif len(set(types)) == 2:
                cl = stats_colors['both']
                n_chans['both'].append(ch)
                
            else:
                # problem...
                logfile.write('Houston we have a problem')
                logfile.write(types)
                continue
                
            subject,ch_name = ch.split('_')
            
            elec = electrode_positions[subject]
            vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
            
            if vert in used_verts:
                vert =+ 1
            
            brain.add_foci(vert, hemi='lh',
                           color=cl, alpha=1, scale_factor=0.8,
                           coords_as_verts=True)
            used_verts.append(vert)
        
        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        total_n_elec = sum([len(chs) for _,chs in n_chans.items()])
        ax.set_title(f'Sensitive electrodes ({total_n_elec})\nSyntax: {len(n_chans["syntax"])}; probability: {len(n_chans["probability"])}; shared: {len(n_chans["both"])}')
        fig.savefig(f'{FIG_PATH}/{band}-main-syntax-statistics.svg', bbox_inches='tight')
        
        # # # # # all contributing features
        cmap = sns.color_palette('hsv', n_colors = len(FEATURES))    
        cmap_dict = {tuple(sorted(fts[3:])): cl for cl, fts in zip(cmap, sorted(FEATURES.values()))}
        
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
        fig,ax=plt.subplots(figsize=(9,9))
        
        used_verts = []
        for ch,ft in features_per_channel.items():
            
            cl = cmap_dict[tuple(sorted(ft))]
            
            subject,ch_name = ch.split('_')
            
            elec = electrode_positions[subject]
            vert = elec.loc[elec['ch_name'] == ch_name, 'vert'].values[0]
            
            if vert in used_verts:
                vert =+ 1
            
            brain.add_foci(vert, hemi='lh',
                           color=cl, alpha=1, scale_factor=0.7,
                           coords_as_verts=True)
            used_verts.append(vert)
            
        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f'{band}: feature combinations')
        
        markers = [plt.Line2D([0,0],[0,0], color=color, marker='o', linestyle='') for color in cmap_dict.values()]
        plt.legend(markers, [', '.join([k for k in key]) for key in cmap_dict.keys()], numpoints=1, frameon=False, bbox_to_anchor=[2.1,0.75])
        plt.tight_layout()
       
        fig.savefig(f'{FIG_PATH}/{band}-main-contributing-features.svg', bbox_inches='tight')
        
        total_n_elec = sum([len(chs) for _,chs in n_chans.items()])
        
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
    
        for key,values in combicount.items():
            logfile.write(f'{key}: {str(values)}')
            
        # the electrodes for the split-analysis, what were they doing in the main analysis?
        signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
        split_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
        
        # add a split-feature
        split_band['split_type'] = np.zeros((len(split_band)))
        for model in split_band['model'].unique():
            # get the split features present in the model
            split_type = FEATURES_SPLIT[model][-1:][0].split('_')
            split_type = '-'.join([split_type[0],split_type[-1]])
            
            split_band.loc[split_band['model']==model, 'split_type'] = [split_type]*len(split_band.loc[split_band['model']==model])
   
        split_band['unique_ch_id'] = split_band['subject'] + '_' + split_band['ch_name']
        split_signi = split_band.loc[split_band['pvalue'] <= 0.05]
        
        main_split_map = {'bottomup-surprisal':[],
                          'bottomup-entropy':[],
                          'topdown-surprisal':[],
                          'topdown-entropy':[]}     
        
        for split_type in main_split_map.keys():
            
            split_signi_type = split_signi.loc[split_signi['split_type'] == split_type]
            
            for channel in split_signi_type['unique_ch_id'].unique():
                        
                if df_band.loc[(df_band['unique_ch_id'] == channel)&(df_band['feature'] == splittype.split('-')[0]), 'tvalue'].values[0] < 0 or df_band.loc[(df_band['unique_ch_id'] == channel)&(df_band['feature'] == splittype.split('-')[1]), 'tvalue'].values[0] < 0:
                    logfile.write(f'{channel}, {splittype}, (one of) the relevant features had negative coefficients\n')
                    continue
                    
                try:
                    main_split_map[splittype].append(features_per_channel[channel])
                except KeyError:
                    main_split_map[splittype].append(np.array([], dtype=object))
                    logfile.write(f'{splittype}\n')
                    logfile.write(f'The main effects were not significant for this channel: {channel}\n')
                    logfile.write('Best model: {df_band.loc[df_band["unique_ch_id"] == channel, "best_model"].values[0]}\n')
                    logfile.write(df_band.loc[df_band['unique_ch_id'] == channel, ['feature', 'coef', 'tvalue', 'pvalue']].to_string())
                    logfile.write('\n')
            
            with open(f'{RES_PATH}/{band}-main-to-split-map.pkl', 'wb') as f:
                pickle.dump(main_split_map, f)
            
# %%
band = 'delta'

for band in ['delta', 'nelson-gamma', 'theta']:
    print(band)
    with open(f'{RES_PATH}/{band}-main-to-split-map.pkl', 'rb') as f:
        
        main_split_map = pickle.load(f)

    for split_type, features in main_split_map.items():
        
        print(split_type, len(features))
        sortft = [tuple(sorted(ft)) for ft in features]
        
        types = {f: 0 for f in list(set(sortft))}
        
        for ft in sortft:
            types[ft] += 1 
            
        for combi, number in types.items():
            print(f'{combi}: {number}')
        print('\n')
        
    print('\n')

# %% plot the syntax divide per participant
color_map = {'both': 'mediumpurple',
             'bottomup': 'mediumvioletred',
             'topdown': 'royalblue' }


for band in ['delta', 'nelson-gamma', 'theta']:
    
    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    df_band = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)] # subset the significant positive coefficients
    
    for subject in SUBJECTS:
        
        ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
        pos = np.array([ch['loc'][:3] for ch in ecog_chs])
                    
        fig,ax=plt.subplots(figsize=(7,9))
        
        # and now for the 'pure stats' versus 'pure syntax' and 'shared'
        brain = mne.viz.Brain(
            subject,
            "lh",
            'pial',
            subjects_dir=subjects_dir,
            cortex='gainsboro',
            alpha=1,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=subject,
            silhouette=True)
        
        brain.add_annotation('aparc', borders=True, color='white')
        
        sub = df_band.loc[df_band['subject'] == subject]
        
        #used_verts = []
        for ch_name in sub['ch_name'].unique():
            
            fts = sub.loc[sub['ch_name'] == ch_name, 'feature'].values
            
            if 'bottomup' in fts and 'topdown' in fts:
                cl = color_map['both']
            elif 'bottomup' in fts:
                cl = color_map['bottomup']
            elif 'topdown' in fts:
                cl = color_map['topdown']
            else:
                continue

            coord = ecog_chs[np.where([ecog_chs[i]['ch_name'] == ch_name for i in range(len(ecog_chs))])[0][0]]['loc'][:3] * 1000
                    
            brain.add_foci(coord, hemi='lh',
                           color=cl, alpha=1, scale_factor=0.7,
                           coords_as_verts=False)
            used_verts.append(vert)
            
        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f'{band}, {subject}')
        plt.tight_layout()
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-main-syntax+.svg',  bbox_inches='tight')
                
# %% plot the stats divide per participant
color_map = {'both': 'orange',
            'surprisal': 'orangered',
            'entropy': 'yellow'}


for band in ['delta', 'nelson-gamma', 'theta']:
    
    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    df_band = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)] # subset the significant positive coefficients
    
    for subject in SUBJECTS:
        
        ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
        pos = np.array([ch['loc'][:3] for ch in ecog_chs])
                    
        fig,ax=plt.subplots(figsize=(7,9))
        
        # and now for the 'pure stats' versus 'pure syntax' and 'shared'
        brain = mne.viz.Brain(
            subject,
            "lh",
            'pial',
            subjects_dir=subjects_dir,
            cortex='gainsboro',
            alpha=1,
            background="white",
            views=['lateral', 'medial'],
            size=(1600, 3200),
            title=subject,
            silhouette=True)
        
        brain.add_annotation('aparc', borders=True, color='white')
        
        sub = df_band.loc[df_band['subject'] == subject]
        
        #used_verts = []
        for ch_name in sub['ch_name'].unique():
            
            fts = sub.loc[sub['ch_name'] == ch_name, 'feature'].values
            
            if 'surprisal' in fts and 'entropy' in fts:
                cl = color_map['both']
            elif 'surprisal' in fts:
                cl = color_map['surprisal']
            elif 'entropy' in fts:
                cl = color_map['entropy']
            else:
                continue

            coord = ecog_chs[np.where([ecog_chs[i]['ch_name'] == ch_name for i in range(len(ecog_chs))])[0][0]]['loc'][:3] * 1000
                    
            brain.add_foci(coord, hemi='lh',
                           color=cl, alpha=1, scale_factor=0.7,
                           coords_as_verts=False)
            used_verts.append(vert)
            
        brain.show_view(row=1, elevation=130)
        img = brain.screenshot()
        brain.close()
        
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f'{band}, {subject}')
        plt.tight_layout()
        fig.savefig(f'{FIG_PATH}/{subject}/{subject}-{band}-main-statistics+.svg',  bbox_inches='tight')             
            
# %% predictive and reactive
feat_groups = {'predictive': ['entropy', 'topdown'],
             'reactive': ['surprisal', 'bottomup'],
             'syntax': ['bottomup', 'topdown'],
             'probability': ['surprisal', 'entropy']}

group_cols = {'predictive/syntax': 'teal',
              'predictive/probability': 'turquoise',
              'predictive/both': 'darkturquoise',
              
              'reactive/syntax': 'mediumvioletred',
              'reactive/probability': 'hotpink',
              'reactive/both': 'deeppink',
              
              'both/syntax': 'indigo',
              'both/probability': 'mediumpurple',
              'both/both': 'rebeccapurple'
    
    }
             

for band in ['delta', 'nelson-gamma', 'theta']:

    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name']
    
    signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
    
    features_per_channel = {}
    for channel in signi['unique_ch_id'].unique():
        ch_data = signi.loc[signi['unique_ch_id'] == channel]
        features_per_channel[channel] = ch_data['feature'].values
    
    # predictive/reactive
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
        title='anticipatorialitinessy',
        silhouette=True)
    
    brain.add_annotation('aparc', borders=True, color='white')
    
    fig,ax=plt.subplots(figsize=(6,6))
    
    ncounts = {key:0 for key in group_cols}
    for ch,ft in features_per_channel.items():
        
        c1 = None
        c2 = None
        
        predictivity = [f in feat_groups['predictive'] for f in ft]
        reactivity = [f in feat_groups['reactive'] for f in ft]
        syntax = [f in feat_groups['syntax'] for f in ft]
        probability = [f in feat_groups['probability'] for f in ft]
        
        if any(predictivity) and any(reactivity):
            
            c1 = 'both'
        
        elif any(predictivity):
            
            c1 = 'predictive'
            
        elif any(reactivity):
            
            c1 = 'reactive'
            
        else:
            raise KeyError('Features cannot be grouped')
            
        if any(syntax) and any(probability):
            
            c2 = 'both'
            
        elif any(syntax):
            
            c2 = 'syntax'
            
        elif any(probability):
            
            c2 = 'probability'
        
        else:
            raise KeyError('Features cannot be grouped')
            
        cname = '/'.join([c1,c2])
        color = group_cols[cname]
        
        ncounts[cname] += 1
        
        subject,ch_name = ch.split('_')
        
        elec = electrode_positions[subject]
        vert = elec.loc[elec['ch_name'] == ch_name, 'vert']
        
        brain.add_foci(vert, hemi='lh',
                       color=color, alpha=1, scale_factor=0.8,
                       coords_as_verts=True)
    
    brain.show_view(row=1, elevation=130)
    img = brain.screenshot()
    brain.close()
    
    ax.imshow(img)
    ax.set_axis_off()
    
    print(band)
    ntot = sum([n for n in ncounts.values()])
    print(f'total predictive: {sum([ncounts[n] for n in ncounts.keys() if n.startswith("predictive")])}, {int((sum([ncounts[n] for n in ncounts.keys() if n.startswith("predictive")])/ntot)*100)}%')
    print(f'total reactive: {sum([ncounts[n] for n in ncounts.keys() if n.startswith("reactive")])}, {int((sum([ncounts[n] for n in ncounts.keys() if n.startswith("reactive")])/ntot)*100)}%')
    print(f'total both: {sum([ncounts[n] for n in ncounts.keys() if n.startswith("both")])}, {int((sum([ncounts[n] for n in ncounts.keys() if n.startswith("both")])/ntot)*100)}%')

    markers = [plt.Line2D([0,0],[0,0], color=color, marker='o', linestyle='') for color in group_cols.values()]
    plt.legend(markers, [f'{name} ({n}, {int(np.round((n/sum([n for n in ncounts.values()]))*100))}%)' for name,n in ncounts.items()], numpoints=1, frameon=False, bbox_to_anchor=[2.2,0.75]) #  bbox_to_anchor=[2.1,0.75]
   # plt.tight_layout()
    ax.set_title(f'{band} ({sum([n for n in ncounts.values()])})')
    fig.savefig(f'{FIG_PATH}/{band}-main-predictive.svg', bbox_inches='tight')


    #total_n_elec = len(ch_bottomup) + len(ch_topdown) + len(ch_syntshared)
    #ax.set_title(f'Syntactic electrodes (non-exclusive, {total_n_elec})\nBottom-up: {len(ch_bottomup)}; top-down: {len(ch_topdown)}; shared: {len(ch_syntshared)}')
   # fig.savefig(f'{FIG_PATH}/{band}-main-syntax+.svg', bbox_inches='tight')
    
# %% nearest neighbors analysis
import scipy

for band in ['delta', 'nelson-gamma', 'theta']:
    
    #%%
    band = 'delta'
    
    # load the values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name']
    
    signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
    
    features_per_channel = {}
    for channel in signi['unique_ch_id'].unique():
        ch_data = signi.loc[signi['unique_ch_id'] == channel]
        features_per_channel[channel] = ch_data['feature'].values

    #%%
    # for all channels that have X, what kind of channel is its nearest neighbor?
    #for channel,feats in features_per_channel.items():
        
    #    neighbor = 
        
           
    # %% distance to channels of the same versus other types
    dist_dict = {'both-syntax': [],
                 'both-probability': [],
                 'both-both': [],
                 'probability-syntax': [],
                 'probability-probability': [],
                 'syntax-syntax': []
                 }
    
    for subject in SUBJECTS:
        
        sub = signi.loc[signi['subject'] == subject]
        info = surface_infos[subject]
        
        locs = [info['chs'][i]['loc'][:3] for i in range(len(info['ch_names']))]    
        
        tree = scipy.spatial.KDTree(locs)
        
        ## let's do rough division first
        ch_types = {'syntax': [],
                    'probability': [],
                    'both': []}
        
        for ch_name in sub['ch_name'].unique():
            
            ch_idx = info['ch_names'].index(ch_name)
            ch_df = sub.loc[sub['ch_name'] == ch_name]
            fts = ch_df['feature'].values

            if len(fts) > 2:
                ch_types['both'].append(ch_idx)

            else:
                if 'topdown' in fts or 'bottomup' in fts:
                    if 'entropy' in fts or 'surprisal' in fts:
                        ch_types['both'].append(ch_idx)
                    else:
                        ch_types['syntax'].append(ch_idx)
                else:
                    ch_types['probability'].append(ch_idx)

        # distances
        done_tps = []
        for ch_type, ch_idx in ch_types.items():
            if len(ch_idx) == 0:
                print('{subject}: No channels of type {other_type}')
                continue
            ch_locs = [info['chs'][i]['loc'][:3] for i in ch_idx]
            
            # we get all distances to the other electrodes
            distances, neighbors = tree.query(ch_locs, k=len(info['ch_names']))
            
            for other_type, other_idx in ch_types.items():
                tp = '-'.join(sorted([ch_type, other_type]))
                if tp in done_tps:
                    continue
                
                else:
                    if len(other_idx) == 0:
                        print(f'{subject}: No channels of type {other_type}')
                        continue
                        
                    else:
                        # calculate the mean distance and std to the other features
                        mn = np.mean(distances[:,np.array(other_idx)])
                        sd = np.std(distances[:,np.array(other_idx)])
                    
                        print(f'Distance {ch_type} and {other_type}: {np.round(mn,3)} (sd {np.round(sd,3)})')
                        dist_dict[tp].append(distances[:,np.array(other_idx)])
                        
                        done_tps.append(tp)
                
for dist_type, distances in dist_dict.items():
    fig,ax=plt.subplots()
    for sub in distances:
        ax.hist([np.mean(s) for s in sub], bins=np.linspace(0,0.25,50), alpha=0.5)
    ax.set_title(dist_type)
        
# %%
    # %% distance to channels of the same versus other types
    dist_dict = {'both-both': [],
                 'both-bottomup': [],
                 'both-topdown': [],
                 'bottomup-topdown': [],
                 'bottomup-bottomup': [],
                 'topdown-topdown': []
                 }
    
    for subject in SUBJECTS:
        
        sub = signi.loc[signi['subject'] == subject]
        info = surface_infos[subject]
        
        locs = [info['chs'][i]['loc'][:3] for i in range(len(info['ch_names']))]    
        
        tree = scipy.spatial.KDTree(locs)
        
        ## let's do rough division first
        ch_types = {'topdown': [],
                    'bottomup': [],
                    'both': []}
        
        for ch_name in sub['ch_name'].unique():
            
            ch_idx = info['ch_names'].index(ch_name)
            ch_df = sub.loc[sub['ch_name'] == ch_name]
            fts = ch_df['feature'].values

            if 'topdown' in fts and 'bottomup' in fts:

                ch_types['both'].append(ch_idx)
            elif 'topdown' in fts:
                    ch_types['topdown'].append(ch_idx)
            elif 'bottomup' in fts:
                ch_types['bottomup'].append(ch_idx)
                
            else:
                continue

        # distances
        done_tps = []
        for ch_type, ch_idx in ch_types.items():
            if len(ch_idx) == 0:
                print('{subject}: No channels of type {other_type}')
                continue
            ch_locs = [info['chs'][i]['loc'][:3] for i in ch_idx]
            
            # we get all distances to the other electrodes
            distances, neighbors = tree.query(ch_locs, k=len(info['ch_names']))
            
            for other_type, other_idx in ch_types.items():
                tp = '-'.join(sorted([ch_type, other_type]))
                if tp in done_tps:
                    continue
                
                else:
                    if len(other_idx) == 0:
                        print(f'{subject}: No channels of type {other_type}')
                        continue
                        
                    else:
                        # calculate the mean distance and std to the other features
                        mn = np.mean(distances[:,np.array(other_idx)])
                        sd = np.std(distances[:,np.array(other_idx)])
                    
                        print(f'Distance {ch_type} and {other_type}: {np.round(mn,3)} (sd {np.round(sd,3)})')
                        dist_dict[tp].append(distances[:,np.array(other_idx)])
                        
                        done_tps.append(tp)
        
                #%%
for dist_type, distances in dist_dict.items():
    fig,ax=plt.subplots()
    for sub in distances:
        ax.hist([np.mean(s) for s in sub], bins=np.linspace(0,0.25,50), alpha=0.5)
    ax.set_title(dist_type)
        
        
        #%%
        for ix, (ch_name,loc) in enumerate(zip(info['ch_names'], locs)):
            
            # find nearest neighbor
            dist, neighb = tree.query(loc, k=2)
            print(ix,neighb)
        
        
       # slocs = set(['_'.join([str(l) for l in info['chs'][i]['loc'][:3]]) for i in range(len(info['ch_names']))])
        
       # if len(slocs) != len(info['ch_names']):
        #    print(subject)
         #   continue
        
        else:
            
            # adjacency matrix
            adjacency, ch_names = mne.channels.find_ch_adjacency(info, ch_type=None)
            
            mne.viz.plot_ch_adjacency(info, adjacency, ch_names=ch_names)
            
            tree = scipy.spatial.KDTree(locs)
            
            for ix, channel in enumerate(ch_names):
                
                tree.query(ix)
                
            
        
        
        
        
        
        
        
        