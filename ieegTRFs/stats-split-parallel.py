# -*- coding: utf-8 -*-
"""
Created on Tue Jul 15 10:02:43 2025

Statistics on the split models.

Flow of the script:
    - Load csv that contains info about which features *do not negatively* contribute
        in each parcel
    - Per parcel,
        - Examine contribution of split against null models
        - If positive:
            -  Examine splits for all features in TRFs
            - (For reference: examine split of null models)
        - Visualize together

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import mne
import pickle
import scipy
import ast

from joblib import Parallel, delayed
from ieegTRFs.config import *
from ieegTRFs.ieeg import *
from ieegTRFs.stats import rvals_split_against_random
from ieegTRFs.utils import lag_span

# progress bar
import tqdm
from tqdm_joblib import tqdm_joblib

# %% settings
bands = ['nelson-gamma', 'delta', 'theta'] #['delta', 'theta', 'gamma']
mode = None
take = None

# %% load the surface info and trans
SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False) for subject in SUBJECTS}

# load the labels
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)


# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

 # compute source maps for all subjects
morphs = {
     subject: mne.compute_source_morph(
         src=source_spaces[subject],
         subject_from=subject,
         subject_to='fsaverage',
         src_to=src_to,
         subjects_dir=subjects_dir,
         verbose=False
     )
     for subject in SUBJECTS
 }

# %% loop over the bands
for band in bands:
    
    # collect the results here
    all_band_results = []
    
    # load the csv of the t-values from the main analysis - this csv gives info
    # about the relevant features per parcel
    df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')
    
    # load the R2-values - this csv gives info about the relevant subjects
    rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
    df_rvals = pd.read_csv(rvals_fname)
    
    # generate (parcel, model) tasks
    band_tasks = []
    for parcel in df_rtvals['label'].unique():
        if parcel == '???-lh':
            continue
        parcel_vals = df_rtvals[df_rtvals['label'] == parcel]
        
        # identify features
        # not: t-value is negative AND p-value is smaller than 0.05
        fts = parcel_vals.loc[~((parcel_vals['tvalue'] < 0) & (parcel_vals['pvalue'] <= 0.05)), 'feature'].values
        for model, mfts in SPLIT_MAP.items():
            if len(mfts) == len(fts) and sorted(mfts) == sorted(fts):
                band_tasks.append((parcel, model))
 
    print(f"\nProcessing band: {band}")
    pbar = tqdm.tqdm(total=len(band_tasks), desc=f"Band '{band}' progress", dynamic_ncols=True)

    for parcel, model in band_tasks:
        pbar.set_postfix({'Parcel': parcel, 'Model': model})

        # discard the features that have significantly negative R2 values
        parcel_vals = df_rtvals[df_rtvals['label'] == parcel]
        parcel_rvals = df_rvals[df_rvals['label'] == parcel]
        
        # extract subjects
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        lbl = next(lbl for lbl in labels if lbl.name == parcel)

        # load these R-values (for these subjects and localize them
        all_rvals = []
        all_randvals = []

        # extract the R-values for the parcel
        results = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_rvals)(
            subject, band, model, lbl,
            surface_infos[subject], source_spaces[subject], transes[subject],
            morphs[subject], src_to, mode, take, is_random=False
        ) for subject in subs)

        all_rvals.extend([r for r in results if r is not None])
        
        for subject in subs:
            rand_res = extract_label_rvals(subject, band, model, lbl,
                                           surface_infos[subject], source_spaces[subject], transes[subject],
                                           morphs[subject], src_to, mode, take, is_random=True)
            
            all_randvals.append(rand_res)
            
        # do the t-tests on the random outcomes in parallel
        testresults = Parallel(n_jobs=12, prefer='threads')(delayed(rvals_split_against_random)(
            results, all_randvals, randi, band, parcel, model, subs) for randi in range(1000))
        
        all_band_results.append(testresults)

        pbar.update(1)       
    
    # store the stats for this band
    df_band = pd.DataFrame(all_band_results)
    df_band.to_csv(f'{RES_PATH}/{band}-split-tvals.csv', index=False)

    pbar.close()
    
#%% fix erroneous files if necessary
for band in bands:
    
    if not os.path.isfile(f'{RES_PATH}/{band}-split-tvals.csv'):
        df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals-i.csv')
        
        df_rows = []
        for row in df_band.iterrows():
            
            tmplist = [ast.literal_eval(c) for c in list(row[1])]
            tmp = pd.DataFrame(tmplist)
            
            df_rows.append(tmp)
            
        df_test = pd.concat(df_rows, ignore_index=True)
        df_test.to_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    else:
        continue

# %% stats on the trfs
import matplotlib.pyplot as plt
import seaborn as sns

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# load the csv for each band
bands = ['nelson-gamma'] #['delta', 'theta', 'gamma'] # restate for debugging purposes
mode = None
plot = True

for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    
    # TEMPORARY
    # load the R2-values - this csv gives info about the relevant subjects
    rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
    df_rvals = pd.read_csv(rvals_fname)
    
    band_results = []
    
    for parcel in df_band['label'].unique():
        
        # TEMPORARY
        parcel_rvals = df_rvals[df_rvals['label'] == parcel]
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        
        # extract parcel data
        # !!!!! change parcel back to label
        parcel_data = df_band.loc[df_band['label'] == parcel]
        
        label_trfs = {}
        
        for model in parcel_data['model'].unique():
            
            model_data = parcel_data.loc[parcel_data['model'] == model]
            
            df = model_data['df'].unique()
            if len(df) > 1:
                raise ValueError('One test cannot have multiple degrees of freedom, check code')
            
            # we put the critical value at slightly higher than p = 0.05
            # then we test whether the observed t-distribution is significantly
            # higher than that
            critical_tvalue = abs(scipy.stats.t.ppf(0.05, df[0]))
        
            # check significance of the tvalues
            t_observed = model_data['statistic'].values 
            
            if np.mean(t_observed) >= critical_tvalue:
                print(band, parcel, model, critical_tvalue, np.mean(t_observed))
            
            # ttest
            result = scipy.stats.ttest_1samp(t_observed, critical_tvalue, alternative="greater")
            
            band_results.append({'band': band,
                                 'label': parcel,
                                 'model': model,
                                 'tvalue': result.statistic,
                                 'pvalue': result.pvalue,
                                 'nsub': len(subs)})
             
            if plot:
                if result.pvalue <= 0.05:
                    
                    # significan teffect
                    print(f'{band}, {parcel}, {model}: significant effect! (t({df[0]}) = {np.round(result.statistic,2)}, p = {np.round(result.pvalue,3)})\n')
                    
                    # load the trfs for that band and model
                    subs = ast.literal_eval(model_data['subjects'].unique()[0])
                    lbl = next(lbl for lbl in labels if lbl.name == parcel)
                    
                    # get the split features present in the model
                    split_fts = FEATURES_SPLIT[model][-2:]
                    
                    # actual split trfs
                    trf_list = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
                        subject, band, model, lbl, surface_infos[subject],
                        source_spaces[subject], transes[subject], morphs[subject],
                        src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=False)
                        for subject in subs)
                    
                    trfs = {ft: [] for ft in split_fts}
                       
                    for sub in trf_list:
                        trfs[split_fts[0]].append(sub[split_fts[0]])
                        trfs[split_fts[1]].append(sub[split_fts[1]])
                        
                    # do a t-test here
                    t_obs, _ = scipy.stats.ttest_rel(trfs[split_fts[0]],trfs[split_fts[1]],axis=0)
                    
                    # load the random trfs
                    trf_rand_list = []
                    for subject in subs:
                        trf_rand_list.append(extract_label_trf(subject, band, model, lbl, surface_infos[subject],
                                                     source_spaces[subject], transes[subject], morphs[subject],
                                                     src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=True))
                    
                    rand_results = Parallel(n_jobs=-1, prefer='threads')(delayed(scipy.stats.ttest_rel)(
                        [trf_rand_list[subix][split_fts[0]][randi] for subix in range(len(subs))],
                        [trf_rand_list[subix][split_fts[1]][randi] for subix in range(len(subs))],axis=0)
                        for randi in range(100))
                    
                    t_null = np.array([t.statistic for t in rand_results]).T
                   
                    fig,ax=plt.subplots(ncols=2, figsize=(6,3))
                    
                    ax[0].margins(x=0)
                    ax[0].plot(times, np.mean(trfs[split_fts[0]],axis=0), color='orangered', label=split_fts[0])
                    ax[0].fill_between(times,
                        np.mean(trfs[split_fts[0]],axis=0)-np.std(trfs[split_fts[0]],axis=0),
                        np.mean(trfs[split_fts[0]],axis=0)+np.std(trfs[split_fts[0]],axis=0),
                        color='orangered',alpha=0.5, label='_nolegend_')
                    
                    ax[0].plot(times, np.mean(trfs[split_fts[1]],axis=0), color='cornflowerblue', label=split_fts[1])
                    ax[0].fill_between(times,
                        np.mean(trfs[split_fts[1]],axis=0)-np.std(trfs[split_fts[1]],axis=0),
                        np.mean(trfs[split_fts[1]],axis=0)+np.std(trfs[split_fts[1]],axis=0),
                        color='cornflowerblue',alpha=0.5, label='_nolegend_')
                    
                    ax[0].legend(split_fts, frameon=False)
                    ax[0].set_title('split TRFs')
                    ax[0].set_xlabel('time (s)')
                    ax[0].set_ylabel('coef. (a.u.)')
                    
                    ax[1].margins(x=0)
                    ax[1].plot(times, t_null, color='grey', alpha=0.4, label='_nolegend_')
                    ax[1].plot(times, t_obs, color='red', alpha=1, label='observed')
                    ax[1].legend(frameon=False)
                    ax[1].set_title('difference t-values')
                    ax[1].set_xlabel('time (s)')
                    ax[1].set_ylabel('t-value')
                    
                    plt.suptitle(f'{band} band, {parcel}\n{model}')
                    sns.despine()
                    plt.tight_layout()
                    
                 #   fig.savefig(f'{FIG_PATH}/{band}-{model}-{parcel}-split-TRF.svg')
 
    band_results = pd.DataFrame(band_results)
    band_results.to_csv(f'{RES_PATH}/{band}-split-rvals-tvalues.csv')             
       
##########################################################################################################
##########################################################################################################
#%%# %% stats on the trfs - mean only
# instead of doing another t-test on those 100 t-values, we simply take the average
import matplotlib.pyplot as plt
import seaborn as sns

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# load the csv for each band
bands = ['delta', 'nelson-gamma'] #['delta', 'theta', 'gamma'] # restate for debugging purposes
mode = None
plot = True

SMALL_SIZE = 10
MEDIUM_SIZE = 12
BIGGER_SIZE = 14

plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
    
    # TEMPORARY
    # load the R2-values - this csv gives info about the relevant subjects
    rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
    df_rvals = pd.read_csv(rvals_fname)
    
    band_results = []
    
    for parcel in df_band['label'].unique():
        
        # TEMPORARY
        parcel_rvals = df_rvals[df_rvals['label'] == parcel]
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        
        # extract parcel data
        # !!!!! change parcel back to label
        parcel_data = df_band.loc[df_band['label'] == parcel]
        
        label_trfs = {}
        
        for model in parcel_data['model'].unique():
            
            model_data = parcel_data.loc[parcel_data['model'] == model]
            
            df = model_data['df'].unique()
            if len(df) > 1:
                raise ValueError('One test cannot have multiple degrees of freedom, check code')
            
            # we put the critical value at slightly higher than p = 0.05
            # then we test whether the observed t-distribution is significantly
            # higher than that
            critical_tvalue = abs(scipy.stats.t.ppf(0.05, df[0]))
        
            # check significance of the tvalues
            t_observed = model_data['statistic'].values 
            
            if np.mean(t_observed) >= critical_tvalue:
             #   print(band, parcel, model, critical_tvalue, np.mean(t_observed))
            
                # significan teffect
                print(f'{band}, {parcel}, {model}: significant effect!')
                
                # load the trfs for that band and model
                subs = ast.literal_eval(model_data['subjects'].unique()[0])
                lbl = next(lbl for lbl in labels if lbl.name == parcel)
                
                # get the split features present in the model
                split_fts = FEATURES_SPLIT[model][-2:]
                
                # actual split trfs
                trf_list = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
                    subject, band, model, lbl, surface_infos[subject],
                    source_spaces[subject], transes[subject], morphs[subject],
                    src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=False)
                    for subject in subs)
                
                trfs = {ft: [] for ft in split_fts}
                   
                for sub in trf_list:
                    trfs[split_fts[0]].append(sub[split_fts[0]])
                    trfs[split_fts[1]].append(sub[split_fts[1]])
                    
                # do a t-test here
                t_obs, _ = scipy.stats.ttest_rel(trfs[split_fts[0]],trfs[split_fts[1]],axis=0)
                
                # load the random trfs
                trf_rand_list = []
                for subject in subs:
                    trf_rand_list.append(extract_label_trf(subject, band, model, lbl, surface_infos[subject],
                                                 source_spaces[subject], transes[subject], morphs[subject],
                                                 src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=True))
                
                rand_results = Parallel(n_jobs=-1, prefer='threads')(delayed(scipy.stats.ttest_rel)(
                    [trf_rand_list[subix][split_fts[0]][randi] for subix in range(len(subs))],
                    [trf_rand_list[subix][split_fts[1]][randi] for subix in range(len(subs))],axis=0)
                    for randi in range(100))
                
                t_null = np.array([t.statistic for t in rand_results]).T
               
                # extract text for titles
                split_type = FEATURES_SPLIT[model][-1:][0].split('_')
                split_title = ' TRF split by '.join([split_type[0],split_type[-1]])
                
                fig,ax=plt.subplots(ncols=2, figsize=(7,3))
                
                # also plot the TRFs with a significance bar underneath
                # significance bar: if t >= np.percentile(t_rand, 95)
                sign_mask = np.array([True if (t_obs[i] >= np.percentile(t_null[i,:], 97.5)) or (t_obs[i] <= np.percentile(t_null[i,:], 2.5))  else np.nan for i,_ in enumerate(times)],dtype=float)
                
                ax[0].margins(x=0)
                ax[0].plot(times, np.mean(trfs[split_fts[0]],axis=0), color='orangered', 
                           label=split_fts[0].split('_')[1], lw=2, zorder=3)
                ax[0].fill_between(times,
                    np.mean(trfs[split_fts[0]],axis=0)-np.std(trfs[split_fts[0]],axis=0),
                    np.mean(trfs[split_fts[0]],axis=0)+np.std(trfs[split_fts[0]],axis=0),
                    color='orangered',alpha=0.5, label='_nolegend_', zorder=1)
                
                ax[0].plot(times, np.mean(trfs[split_fts[1]],axis=0), color='cornflowerblue', 
                           label=split_fts[1].split('_')[1], lw=2, zorder=3)
                ax[0].fill_between(times,
                    np.mean(trfs[split_fts[1]],axis=0)-np.std(trfs[split_fts[1]],axis=0),
                    np.mean(trfs[split_fts[1]],axis=0)+np.std(trfs[split_fts[1]],axis=0),
                    color='cornflowerblue',alpha=0.5, label='_nolegend_', zorder=1)
                ax[0].plot(times, sign_mask*0.02,
                    transform=ax[0].get_xaxis_transform(), color='k', lw=4)
                
                ax[0].legend([split_fts[0].split('_')[1], split_fts[1].split('_')[1]], frameon=False, loc='upper right')

                ax[0].set_title(split_title)
                ax[0].set_xlabel('time (s)')
                ax[0].set_ylabel('coef. (a.u.)')
                
                ax[1].margins(x=0)
                ax[1].plot(times, t_null, color='grey', alpha=0.4, label='_nolegend_')
                ax[1].plot(times, t_obs, color='red', alpha=1, label='observed', lw=2)
                ax[1].legend(frameon=False, loc='upper right')
                ax[1].set_title('difference t-values')
                ax[1].set_xlabel('time (s)')
                ax[1].set_ylabel('t-value')
                ax[1].plot(times, sign_mask*0.02,
                    transform=ax[1].get_xaxis_transform(), color='k', lw=4)
                

               # plt.suptitle(f'{band} band, {parcel.split('_')[1]}\n{split_title}')
                sns.despine()
                plt.tight_layout()
                
                fig.savefig(f'{FIG_PATH}/{band}-{model}-{parcel}-split-TRF-average-POSTER.svg')
                
                # also plot the TRFs with a significance bar underneath

              #  fig,ax=plt.subplots(figsize=(5,3))
            
             #   ax.margins(x=0)
              #  ax.plot(times, np.mean(trfs[split_fts[0]],axis=0), color='orangered', label=split_fts[0])
               # ax.fill_between(times,
                #    np.mean(trfs[split_fts[0]],axis=0)-np.std(trfs[split_fts[0]],axis=0),
                 #   np.mean(trfs[split_fts[0]],axis=0)+np.std(trfs[split_fts[0]],axis=0),
                  #  color='orangered',alpha=0.5, label='_nolegend_')
                
           #     ax.plot(times, np.mean(trfs[split_fts[1]],axis=0), color='cornflowerblue', label=split_fts[1])
            #    ax.fill_between(times,
             #       np.mean(trfs[split_fts[1]],axis=0)-np.std(trfs[split_fts[1]],axis=0),
              #      np.mean(trfs[split_fts[1]],axis=0)+np.std(trfs[split_fts[1]],axis=0),
               #     color='cornflowerblue',alpha=0.5, label='_nolegend_')
                
         #       ax.plot(times, sign_mask*0.02,
         #           transform=ax.get_xaxis_transform(), color='k', lw=4)
                
          #      ax.legend(split_fts, frameon=False, loc='upper right')
           #     ax.set_xlabel('time (s)')
            #    ax.set_ylabel('coef. (a.u.)')
                
              #  plt.suptitle(f'{band} band, {parcel.split('_')[1]}\n{split_title}')
             #   sns.despine()
              #  plt.tight_layout()
                
     #           fig.savefig(f'{FIG_PATH}/{band}-{model}-{parcel}-split-TRF-average-signbar.svg')
            
