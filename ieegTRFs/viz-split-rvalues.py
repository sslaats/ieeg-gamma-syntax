# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 17:10:40 2025

@author: slaats
"""
import pandas as pd
import numpy as np
import scipy

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from ieegTRFs.config import *
from ieegTRFs.utils import lag_span
import ast
import mne

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# load the csv for each band
bands = ['nelson-gamma', 'delta', 'theta'] #['delta', 'theta', 'gamma'] # restate for debugging purposes

labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)
labelnames = [lbl.name for lbl in labels]

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-5, vmax=5)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

for significance in ['average', 'distribution', 'ttest']: 
    
    for band in bands:
        # load the results from the comparison of
        # systematic and random models
        df_random = [pd.read_csv(f'{RES_PATH}/{band}-split-tvals-{ix}.csv') \
                        for ix in range(0,10)]
        df_random = pd.concat(df_random)
        
        # dataframe is now: 1000 columns, n_label rows
        # each column is a dictionary
        # let's fix the dataframe before we continue
        
        df_rows = []
        for ix,row in df_random.iterrows():
            dfs = pd.DataFrame([ast.literal_eval(val) for val in list(row.values)])
            df_rows.append(dfs)
        
        df_random = pd.concat(df_rows)
        
        # add split type column
        # create a column with the split type
        df_random['split_type'] = np.zeros((len(df_random)))
        for model in df_random['model'].unique():
            # get the split features present in the model
            split_type = FEATURES_SPLIT[model][-1:][0].split('_')
            split_type = '-'.join([split_type[0],split_type[-1]])
            
            df_random.loc[df_random['model']==model, 'split_type'] = [split_type]*len(df_random.loc[df_random['model']==model])
    
        # get mean t-values for visualization colors
        df_means = df_random.groupby(by=['label', 'model', 'df', 'split_type']).aggregate(tvalue=pd.NamedAgg('statistic', 'mean'))
        df_means.reset_index(inplace=True)
        
        # create the figure
        # map the t-values onto the colormap
        values_for_cmap = [float(t) for t in df_means['tvalue'].values]
        values_for_cmap.sort()
    
        # get colors corresponding to values
        colors = sm.to_rgba(values_for_cmap)
    
        # create a proper mapping
        colordict = {t:color for t,color in zip(values_for_cmap,colors)}
        bcol = 'white'
        
        # create frame
        fig,axes=plt.subplots(ncols=5, figsize=(12,6), width_ratios=[1,1,1,1,0.07])
        
        results = []
        for ax, split_type in zip(axes, ['topdown-surprisal', 'bottomup-surprisal', \
                                         'topdown-entropy', 'bottomup-entropy']):
            sub_df_means = df_means.loc[df_means['split_type'] == split_type]
                
            brain = mne.viz.Brain(
                "fsaverage",
                "lh",
                "inflated",
                subjects_dir=subjects_dir,
                cortex='linen', #"low_contrast", "bone"
                background="white",
                views=['lateral', 'medial'],
                size=(1600, 3200),
                title=split_type,
                silhouette=True
            )
            
           # brain.add_annotation('HCPMMP1', color='white')
           # loop over the mean t-values
            for idx,row in sub_df_means.iterrows():
                labelname = row['label']
                labinfo = labels[labelnames.index(labelname)]
                
                if labelname == '???-lh':
                    # medial wall?
                    continue
                       
                # determine whether 95% of the comparisons is significant
                t_dist = df_random.loc[(df_random['split_type'] == split_type) &
                                       (df_random['label'] == labelname), 'statistic']
                
                # let's see whether 95% of the comparisons is higher than the critical t-value
                critical_tvalue = abs(scipy.stats.t.ppf(0.05, row['df']))
                
                # write to a file 
                results.append({'split_type': split_type,
                                'label': labelname,
                                'mean_tvalue': row['tvalue'],
                                'sd_tvalue': np.std(t_dist),
                                'median_tvalue': np.median(t_dist),
                                'critical_tvalue': critical_tvalue,
                                'percentile': scipy.stats.percentileofscore(t_dist, critical_tvalue),
                                'df': row['df']
                    })
                
                if significance == 'distribution':
                
                    if np.quantile(t_dist, 0.05) >= critical_tvalue:   
                        pval = 0.05
                    else:
                        pval = 1 
                
                elif significance == 'ttest':
                    result = scipy.stats.ttest_1samp(t_dist, critical_tvalue)
                    if result.statistic > 0:
                        pval = result.pvalue
                        
                    else:
                        pval = 1
                        
                elif significance == 'average':
                    if row['tvalue'] >= critical_tvalue:
                        pval = 0.01
                    else:
                        pval = 1
                
                if pval > 0.05:
                    alpha = 1
                    borders = 0.5
                    bcolor = 'white'
                else:
                    alpha = 1
                    borders = 1
                    bcolor = 'black'
        
                brain.add_label(labinfo, color=colordict[row['tvalue']], alpha=alpha, borders=False)
                brain.add_label(labinfo, color=bcolor, alpha=alpha, borders=borders)
            
            # make sure we see ventrotemporal cortex
            brain.show_view(row=1,elevation=130) 
            
            img = brain.screenshot('rgba')
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title(split_type, fontdict={'fontsize': 'x-large'})
            
        # plot colorbar
        cbar = plt.colorbar(sm, cax=axes[-1], shrink=0.5)
        cbar.set_label(label='t-value', size=12)
        cbar.ax.tick_params(labelsize=12)
        plt.suptitle(f'{band} ({significance})', fontsize='x-large', fontweight='bold')
        plt.tight_layout()
        fig.savefig(f'{FIG_PATH}/{band}-split-rvalues-{significance}.svg')
          
           # fig,ax = plt.subplots()
           # ax.hist(t_dist)
           # ax.axvline(critical_tvalue, color='red')
          
#%%  estimate percentiles and save them for easy access
results = []

for band in bands:
    # load the results from the comparison of
    # systematic and random models
    df_random = [pd.read_csv(f'{RES_PATH}/{band}-split-tvals-{ix}.csv') \
                    for ix in range(0,10)]
    df_random = pd.concat(df_random)
    
    # dataframe is now: 1000 columns, n_label rows
    # each column is a dictionary
    # let's fix the dataframe before we continue
    
    df_rows = []
    for ix,row in df_random.iterrows():
        dfs = pd.DataFrame([ast.literal_eval(val) for val in list(row.values)])
        df_rows.append(dfs)
    
    df_random = pd.concat(df_rows)
    
    # add split type column
    # create a column with the split type
    df_random['split_type'] = np.zeros((len(df_random)))
    for model in df_random['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        df_random.loc[df_random['model']==model, 'split_type'] = [split_type]*len(df_random.loc[df_random['model']==model])

    # get mean t-values for visualization colors
    df_means = df_random.groupby(by=['label', 'model', 'df', 'split_type']).aggregate(tvalue=pd.NamedAgg('statistic', 'mean'))
    df_means.reset_index(inplace=True)
        
    for ax, split_type in zip(axes, ['topdown-surprisal', 'bottomup-surprisal', \
                                     'topdown-entropy', 'bottomup-entropy']):
        sub_df_means = df_means.loc[df_means['split_type'] == split_type]
            
       # brain.add_annotation('HCPMMP1', color='white')
       # loop over the mean t-values
        for idx,row in sub_df_means.iterrows():
            labelname = row['label']
            labinfo = labels[labelnames.index(labelname)]
            
            if labelname == '???-lh':
                # medial wall?
                continue
                   
            # determine whether 95% of the comparisons is significant
            t_dist = df_random.loc[(df_random['split_type'] == split_type) &
                                   (df_random['label'] == labelname), 'statistic']
            
            # let's see whether 95% of the comparisons is higher than the critical t-value
            critical_tvalue = abs(scipy.stats.t.ppf(0.05, row['df']))
            
            # write to a file 
            results.append({'band': band,
                            'split_type': split_type,
                            'label': labelname,
                            'mean_tvalue': row['tvalue'],
                            'sd_tvalue': np.std(t_dist),
                            'median_tvalue': np.median(t_dist),
                            'critical_tvalue': critical_tvalue,
                            'percentile': scipy.stats.percentileofscore(t_dist, critical_tvalue),
                            'df': row['df']
                })
        
resultsdf = pd.DataFrame(results)    

resultsdf.to_csv(f'{RES_PATH}/stats-split-rvalues-distribution.csv')                       
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
           
            
            #%%
            if 
            
            if significance == 'average':
                # we put the critical value at slightly higher than p = 0.05
                # then we test whether the observed t-distribution is significantly
                # higher than that
                critical_tvalue = abs(scipy.stats.t.ppf(0.05, row['df']))
                
                if t >= critical_tvalue:
                    pval = 0.01
                    
                else:
                    pval = 1
                    
            elif significance == 'ttest':
                pval = float(prow['pvalue'])
             
            if pval > 0.05:
                alpha = 1
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='white', alpha=1, borders=0.5)
                #bcol = False
            else:
                alpha = 1 
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='black', alpha=1, borders=1)
                          
            # make sure we see ventrotemporal cortex
            brain.show_view(row=1,elevation=130) 
            
        img = brain.screenshot()
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(split_type, fontdict={'fontsize': 'small'})
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label='t-value', shrink=0.5)
    
    plt.suptitle(band)
    plt.tight_layout()
    
    #%%
   
    # loop over the parcels for visualization
    for parcel in df_means['label'].unique():
        
        
    
  
    
  
    
  
    #%%
    #####    
    band_results = []
    
    for parcel in df_random['label'].unique():
        
        # extract parcel data
        # !!!!! change parcel back to label
        parcel_random = df_random.loc[df_random['label'] == parcel]
        subs = df_random.subjects

for band in bands:
    # load the relevant values
    df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    df = pd.read_csv(f'{RES_PATH}/{band}-split-rvals-tvalues.csv')
    
    # we want a plot with four panels: 
        # - surprisal/bottomup
        # - surprisal/todown
        # - entropy/bottomup
        # - entropy/topdown
    
    df_means = df_band.groupby(by=['label', 'model', 'df', 'subjects']).aggregate(tvalue=pd.NamedAgg('statistic', 'mean'))
    df_means.reset_index(inplace=True)
    
    # create a column with the split type
    df['split_type'] = np.zeros((len(df)))
    df_means['split_type'] = np.zeros((len(df)))
    for model in df['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        n_types = len(df.loc[df['model'] == model])
        df.loc[df['model']==model, 'split_type'] = [split_type]*n_types
        df_means.loc[df_means['model']==model, 'split_type'] = [split_type]*n_types
        
    # create the figure
    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df_means['tvalue'].values]
    values_for_cmap.sort()
    
    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)
    
    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    bcol = 'white'
    
    # create frame
    fig,axes=plt.subplots(ncols=3, figsize=(6,2.5), width_ratios=[1,1,0.05])
    
    for ax, split_type in zip(axes, ['bottomup-surprisal', 'topdown-surprisal']):
        sub_df = df_means.loc[df_means['split_type'] == split_type]
        pvals = df.loc[df['split_type'] == split_type]
        brain = mne.viz.Brain(
            "fsaverage",
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex='linen', #"low_contrast", "bone"
            background="white",
            views=['lateral'],
            size=(1600, 1600),
            title=split_type,
            silhouette=True
        )
        
       # brain.add_annotation('HCPMMP1', color='white')
          
        for (idx,row),(_, prow) in zip(sub_df.iterrows(), pvals.iterrows()):
            labelname = row['label']
            labinfo = labels[labelnames.index(labelname)]
            
            if labelname == '???-lh':
                # medial wall?
                continue
                       
            t = float(row['tvalue'])
            
            if significance == 'average':
                # we put the critical value at slightly higher than p = 0.05
                # then we test whether the observed t-distribution is significantly
                # higher than that
                critical_tvalue = abs(scipy.stats.t.ppf(0.05, row['df']))
                
                if t >= critical_tvalue:
                    pval = 0.01
                    
                else:
                    pval = 1
                    
            elif significance == 'ttest':
                pval = float(prow['pvalue'])
             
            if pval > 0.05:
                alpha = 1
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='white', alpha=1, borders=0.5)
                #bcol = False
            else:
                alpha = 1 
                brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                brain.add_label(labinfo, color='black', alpha=1, borders=1)
                          
            # make sure we see ventrotemporal cortex
            brain.show_view(row=1,elevation=130) 
            
        img = brain.screenshot()
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(split_type, fontdict={'fontsize': 'x-large'})
    
    # plot colorbar
    plt.colorbar(sm, cax=axes[-1], label='t-value', shrink=0.5)
    
    #plt.suptitle(band)
    #plt.tight_layout()
    fig.savefig(f'{FIG_PATH}/{band}-split-rvals-tvalues-{significance}-POSTER.svg')