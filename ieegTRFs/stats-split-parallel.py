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

from joblib import Parallel, delayed
from ieegTRFs.config import *
from ieegTRFs.ieeg import *
from ieegTRFs.stats import rvals_split_against_random

# progress bar
import tqdm
from tqdm_joblib import tqdm_joblib

# %% settings
bands = ['delta', 'theta', 'gamma']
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
            results, all_randvals, randi, band, parcel, model, subs) for randi in range(100))
        
        all_band_results.append(testresults)

        pbar.update(1)       
    
    # store the stats for this band
    df_band = pd.DataFrame(all_band_results)
    df_band.to_csv(f'{RES_PATH}/{band}_split_tvals.csv', index=False)

    pbar.close()
    
# %% stats on the trfs
from mne.label import label_sign_flip
from mne.source_estimate import _pca_flip
from mne.stats import permutation_cluster_test #spatio_temporal_cluster_test
import scipy
import matplotlib.pyplot as plt

def trf_split_against_random(subjects, band, model, 
                                lbl, surface_info, src, trans, morph, src_to, 
                                mode, features,
                                randi):
    # function to parallelize not only the reading of random TRFs but also 
    # do the comparison with the actual data
    random_trfs = {ft:[] for ft in features}
    
    for subject in subjects:
        random_trf = extract_label_subject(subject=subject, band=band, model=model, 
                                            lbl=lbl, surface_info=surface_info[subject], src=src[subject], trans=trans[subject],
                                            morph=morph[subject], src_to=src_to,  mode=mode, 
                                            data_type='TRF', features=features,
                                            is_random=True, randi=randi)
        random_trfs[features[0]].append(random_trf[features[0]])
        random_trfs[features[1]].append(random_trf[features[1]])
              
    tnull,_ = ttest_rel(random_trfs[features[0]], random_trfs[features[1]], axis=0)
    
    return tnull

statfun = lambda x, y: mne.stats.cluster_level.ttest_1samp_no_p(x-y)

# load the csv for each band
bands = ['delta', 'theta', 'gamma'] # restate for debugging purposes
mode = None

for band in bands:
    df_band = pd.read_csv(f'{RES_PATH}/{band}_split_tvals.csv')

    # TEMPORARY
    # load the R2-values - this csv gives info about the relevant subjects
    rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
    df_rvals = pd.read_csv(rvals_fname)
    
    for parcel in df_band['label'].unique():
        print(parcel)
        
        # TEMPORARY
        parcel_rvals = df_rvals[df_rvals['label'] == parcel]
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        
        # extract parcel data
        # !!!!! change parcel back to label
        parcel_data = df_band.loc[df_band['label'] == parcel]
        lbl = next(lbl for lbl in labels if lbl.name == parcel)
        
        label_trfs = {}
        
        for model in parcel_data['model'].unique():
            
            model_data = parcel_data.loc[parcel_data['model'] == model]
            
            # get the significant values
            sign = model_data.loc[model_data['pvalue'] <= 0.05]
            
            if len(sign) >= 95:
                # 95 or more of the permutations are significant!
                
                if np.median(sign['statistic']) > 0:
                    # if the statistic is smaller than zero, splitting makes
                    # the model significantly worse - no need to look at 
                    # those TRFs
                    
                    # get the split features present in the model
                    split_fts = FEATURES_SPLIT[model][-2:]
                    
                    # load the TRF model & put them in the right format
                    label_trfs[parcel] = {ft: [] for ft in split_fts}
                                    
                    # parallelize some of the stuff
                    # extract the TRFs for the parcel
                    trf_list = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_subject)(
                        subject, band, model, lbl,
                        surface_infos[subject], source_spaces[subject], transes[subject],
                        morphs[subject], src_to, mode='pca_flip', data_type='TRF', features = split_fts
                    ) for subject in subs)

                    trfs = {ft: [] for ft in split_fts}
                    
                    for sub in trf_list:
                        trfs[split_fts[0]].append(sub[split_fts[0]])
                        trfs[split_fts[1]].append(sub[split_fts[1]])
                        
                    # do a t-test here
                    t_obs, _ = ttest_rel(trfs[split_fts[0]],trfs[split_fts[1]],axis=0)
                    
                    # load the random models, extract parcel, do t-test
                    t_null = Parallel(n_jobs=-1, prefer='threads')(delayed(trf_split_against_random)(
                        subs, band, model, lbl, surface_infos, source_spaces, transes, morphs, src_to,
                        mode='pca_flip', features=split_fts, randi=randi)
                        for randi in range(100))
                    
                    fig,ax=plt.subplots()
                    for t in t_null:
                        ax.plot(t, color='grey', alpha=0.6)
                    ax.plot(t_obs, color='red', alpha=1)
                    ax.set_title(f'{band}, {parcel}\n{model}')
                    
             #%%
 

 
             
             # %%
                    
                    rand_results = []
                    for subject in subs:
                        sub_rand = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_subject)(
                            subject, band, model, lbl,
                            surface_infos[subject], source_spaces[subject], transes[subject],
                            morphs[subject], src_to,  mode='pca_flip', data_type='TRF', features = split_fts,
                            is_random=True, randi=randi
                        ) for randi in range(100))
                        
                        rand_results.append(sub_rand)
                        
                    

                    
#%%
                    
def trf_split_against_random(subjects, band, model, 
                                lbl, surface_info, src, trans, morph, src_to, 
                                mode, features,
                                randi):
    # function to parallelize not only the reading of random TRFs but also 
    # do the comparison with the actual data
    random_trfs = {ft:[] for ft in features}
    
    for subject in subjects:
        random_trf = extract_label_subject(subject=subject, band=band, model=model, 
                                            lbl=lbl, surface_info=surface_info[subject], src=src[subject], trans=trans[subject],
                                            morph=morph[subject], src_to=src_to,  mode=mode, 
                                            data_type='TRF', features=features,
                                            is_random=True, randi=randi)
        random_trfs[features[0]].append(random_trf[features[0]])
        random_trfs[features[1]].append(random_trf[features[1]])
              
    tnull,_ = ttest_rel(random_trfs[features[0]], random_trfs[features[1]], axis=0)
    
    return tnull
    
    

               
                    
#%%
                    
                    # load the TRFs
                    for subject in subs:
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                       
                        
                        fname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF.pkl'
                        
                        with open(fname, 'rb') as f:
                            TRF_model = pickle.load(f)
                                            
                        for idx, feature in enumerate(split_fts):
                            # get the individual time course
                            ft = TRF_model[feature]
                            
                            # map into source space
                            stc = mne.stc_near_sensors(ft,
                                                       transes[subject],
                                                       subject,
                                                       subjects_dir=subjects_dir,
                                                       src=source_spaces[subject],
                                                       verbose=False)
                            
                            # morph to fsaverage
                            morph = morphs[subject]
                            stc = morph.apply(stc)
                            
                            # get label time-course
                            data = mne.extract_label_time_course(stc, lbl, 
                                                                src=src_to,
                                                                mode='mean',
                                                                allow_empty=True,
                                                                verbose=False)[0]
                            
                            tc = data.copy()
                            
                            # reduce dimensionality
                       #     flip = label_sign_flip(lbl, src_to)
                            
                            # remove all the zeros
                        #    zeroidx = []
                         #   for vertex in range(data.shape[0]):
                          #      if all(data[vertex,:]) == 0: # all zeros
                           #         zeroidx.append(vertex)
                            
                           # if len(zeroidx) == data.shape[0]:
                            #    continue # pp had no sensors in label
                            
                            #if len(zeroidx) > 0:
                             #   data = np.delete(data, np.array(zeroidx),axis=0)
                              #  flip = np.delete(flip, np.array(zeroidx),axis=0)
                            
                            # PCA
                            #tc = _pca_flip(flip, data)
                            
                            # add it to the dictionary
                            label_trfs[parcel][feature].append(tc)
                            
                    # make sure dimensions are correct (nsubj, samples)
                    high = np.vstack(label_trfs[parcel][split_fts[0]])
                    low = np.vstack(label_trfs[parcel][split_fts[1]])
                    
                    threshold = scipy.stats.t.ppf(1-0.05/2, df=len(subs)-1)
                    
                    # perform cluster-based permutation test
                    T, clusters, pvals, H0 = permutation_cluster_test([high, low],
                                                                            threshold=threshold, # p = 0.05
                                                                            stat_fun=statfun, # corresponds to stats.ttest_1samp_no_p
                                                                            n_permutations=1000,
                                                                            tail = 0,
                                                                            verbose=False)
                    
                    print(model)
                    print("There are %d significant clusters\n"%(pvals<=0.1).sum())
                    
                    fig,ax=plt.subplots()
                    ax.plot(np.mean(high, axis=0), color='red')
                    ax.plot(np.mean(low, axis=0), color='blue')
                    ax.legend(split_fts)                    
                    ax.set_title(f'{band}, {parcel}\n{model}\n(sign clus: {(pvals<=0.1).sum()})')
                    
                
    
