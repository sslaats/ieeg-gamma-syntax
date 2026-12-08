# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 14:15:04 2025

@author: slaats
"""
import numpy as np
import pandas as pd
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals
from scipy.stats import percentileofscore

band = 'nelson-gamma'
electrode_df = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/electrodes-locs-affine-rgb.csv')

band_results = []

# step: select sensors and models based on non-zero features
# determine features
stat_feat = ['surprisal', 'entropy']
synt_feat = ['bottomup', 'topdown']

# load the rvalue from main effects
# we use this to see which sensors are appropriate
main_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')

# for every sensor, we identify the features that do not negatively contribute
# if all features contribute negatively, we dismiss the electrode
dismissed_electrodes = []
electrode_model_map = {}
electrode_feats_map = {}

total_n = 0

for subject in SUBJECTS:
    main_sub = main_rvals.loc[main_rvals['subject'] == subject]
    
    for ch_name in main_sub['ch_name'].unique():
        
        main_ch = main_sub.loc[main_sub['ch_name'] == ch_name]
        
        # we want at least one feature significant
     #   signi_fts = main_ch.loc[(main_ch['tvalue'] > 0)&(main_ch['pvalue_max'] <= 0.05), 'feature'].values
     #   if len(signi_fts) == 0:
      #      dismissed_electrodes.append((subject,ch_name))
       #     continue
        
        # remove all negative features, significant or not
        fts = main_ch.loc[~(main_ch['tvalue'] < 0), 'feature'].values
        
        # we need at least two features to *not* be negative
        # one syntactic and one probabilistic feature
        if len(fts) < 2:
            # this is only 29 of them
            dismissed_electrodes.append((subject, ch_name))
            continue
            
        else:
            n_stat = 0
            n_synt = 0
            
            for ft in fts:
                if ft in stat_feat:
                    n_stat += 1
                elif ft in synt_feat:
                    n_synt += 1
            
            if (n_stat > 0)&(n_synt > 0):
                mdls = []
                
                # add the channel and features to a dataframe
                electrode_feats_map[(subject, ch_name)] = fts
                
                # we keep in as many of the features as possible
                stat_ix = []
                synt_ix = []
                for ft in fts:
                    if ft in stat_feat:
                        stat_ix.append(stat_feat.index(ft))
                    elif ft in synt_feat:
                        synt_ix.append(synt_feat.index(ft))
                        
                # now we can find the correct model or models
                # for each possible split, we
                # 1. select the split models that contain these features
                # 2. select the main model that contains all the same features minus the split one
                if len(fts) == 2:
                    mdls.append((f'split_{stat_feat[stat_ix[0]]}_{synt_feat[synt_ix[0]]}', f'main_{stat_feat[stat_ix[0]]}'))
                
                elif len(fts) == 4:
                    for i_, synt_f in enumerate(synt_feat):
                        for stat_f in stat_feat:
                            mdls.append((f'split_distributional_{synt_f}_{stat_f}_{synt_feat[i_-1]}', f'main_distributional_{synt_f}'))
                                            
                else:
                    # multiple models might be possible
                    if n_stat == 2:
                        for stat_f in stat_feat:
                            mdls.append((f'split_distributional_{stat_f}_{synt_feat[synt_ix[0]]}', 'main_distributional'))
                    elif n_synt == 2:
                        for i_, synt_f in enumerate(synt_feat):
                            mdls.append((f'split_{stat_feat[stat_ix[0]]}_{synt_f}_{synt_feat[i_-1]}', f'main_{stat_feat[stat_ix[0]]}_{synt_f}'))
                        
                electrode_model_map[(subject,ch_name)] = mdls
                  
            else:
                # we need a syntactic and a probabilistic feature
                # otherwise it is tossed
                dismissed_electrodes.append((subject,ch_name))
                
# z-score the reconstruction accuracies per sensor using the random splits
z_values = []
z_values_random = []

for idx,(channel_info, models) in enumerate(electrode_model_map.items()):
    subject, ch_name = channel_info
    sub_elec = electrode_df.loc[electrode_df['subject'] == subject]
    sub_elec.reset_index(inplace=True)
    ch_ix = np.where(sub_elec['ch_name'] == ch_name)[0][0]
    
    for split_model,main_model in models:
        
        mdl_sub = split_model.split('_')
        if mdl_sub[-2] in ['topdown', 'bottomup']:
            splitter = split_model.split('_')[-3]
            splitted = split_model.split('_')[-1]
        else:
            splitter = split_model.split('_')[-2]
            splitted = split_model.split('_')[-1]
                     

        # load the models & select the right channel
        syst = load_rvals(subject, band, split_model, is_random=False)[ch_ix]
        rand = load_rvals(subject, band, split_model, is_random=True)
        rand = [r[ch_ix] for r in rand]
        
        if len(rand) != 1000:
            raise ValueError('Not enough splits')
        
        # z-score all values using the mean and standard deviation
        # of the null
        rm = np.mean(rand)
        rs = np.std(rand)
        
        z = ( syst-rm ) / rs
        z_values.append((subject, ch_name, split_model, splitter, splitted, z))
        
        # z-score the random values
        # and create a new dataframe
        for ix,r in enumerate(rand):
            
            z_r = (r - rm) / rs
            z_values_random.append((subject, ch_name, ix, split_model, splitter, splitted, z_r))
                        
df_z_values = pd.DataFrame(data=z_values, columns=['subject', 'ch_name', 'model', 'splitter', 'splitted', 'zvalue'])
df_z_values_random = pd.DataFrame(data=z_values_random, columns=['subject', 'ch_name', 'iteration', 'model', 'splitter', 'splitted', 'zvalue'])

# per effect, extract a max statistic across iterations
max_stats = {}
for splitter in ['surprisal', 'entropy']:
    for splitted in ['topdown', 'bottomup']:
        
        z_rand = df_z_values_random.loc[(df_z_values_random['splitter']==splitter)&(df_z_values_random['splitted']==splitted)]
        
        m = []
        for iteration in z_rand.iteration.unique():
            
            # get the maximum t-value
            m.append(np.max(z_rand.loc[z_rand['iteration'] == iteration, 'zvalue'].values))
        
        max_stats[f'{splitter}_{splitted}'] = np.array(m)
        
# now we use those max stats to obtain a p-value
p = []
for  idx, info in df_z_values.iterrows():
    marray = max_stats[f'{info["splitter"]}_{info["splitted"]}']
    
    p_ = (1 + np.sum(marray >= info['zvalue'])) / (len(marray)+1)
    p.append(p_)

df_z_values['pvalue'] = p

# store the dataframe
df_z_values.to_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2-MAX.csv')
