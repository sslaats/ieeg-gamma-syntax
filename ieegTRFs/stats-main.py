# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 14:30:37 2025

@author: slaats
"""
# %% 
import os
import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.stats import lmer_permutation_test
import mne

from joblib import Parallel, delayed
import tqdm

pd.options.mode.chained_assignment = None
SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
mode = None
take = None

# %% Get HCP MMP parcellation
#mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=subjects_dir, verbose=True)

# %% load the surface info and trans & create src if necessary
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}

source_spaces = dict.fromkeys(SUBJECTS)
for subject in SUBJECTS:
    # read source space
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
        
    source_spaces[subject] = src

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

#%% Extract 
# feature matrix
feat_dict = dict.fromkeys(FEATURES)

for model,features in FEATURES.items():
    feat_vector = np.zeros((len(feats)))
    if 'surprisal' in features:
        feat_vector[0] = 1
    if 'entropy' in features:
        feat_vector[1] = 1
    if 'bottomup' in features:
        feat_vector[2] = 1
    if 'topdown' in features:
        feat_vector[3] = 1

    feat_dict[model] = feat_vector
    
# load the labels
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)

# to do: change the order of operations
# now source space needs to be loaded 3x
for band in ['gamma', 'delta', 'theta']:
     
    allcoefs = []
    rvalscollect = []

    for subject in SUBJECTS:
        
        if subject == 'sub-09':
            continue
        
        # dataframe to aggregate the values
        all_rvals = np.zeros((len(labels), len(FEATURES.keys()), 8), dtype='object')
        
        # loop over the models to get all the reconstruction accuracy values
        for i,(model,features) in enumerate(FEATURES.items()):
                        
            rfname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-R2.npy'
            
            try:
                R_model = np.load(rfname)
            except FileNotFoundError:
                print(f'{subject}: {model} in {band} band does not exist')
                continue
    
            rvals = R_model.copy()
                       
            # turn the values into an evoked
            evokedvals = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                         tmin=0.0,
                                         info=surface_infos[subject])
            
            # now we turn it into a stc
            stc = mne.stc_near_sensors(evokedvals,
                                       transes[subject],
                                       subject,
                                       subjects_dir=subjects_dir,
                                       src=source_spaces[subject],
                                       verbose=False
                                       )
            
            # morph to fsaverage
            morph = morphs[subject]
            stc = morph.apply(stc)
                           
            # extract label R-value using mean
            ltc = mne.extract_label_time_course(stc, labels, src=src_to,
                                                mode=mode,
                                                allow_empty=True,
                                                verbose=False)
                            
            if mode == None:
                
                # remove all zero-values (this means there was no sensor close
                # to these vertices) and turn them into np.nan
                maxvals = []
                for lt in ltc:
                   
                    nozero = lt.copy()[lt != 0]
                    if len(nozero) == 0:
                        maxvals.append(np.nan)
                    else:
                        if take == 'mean':
                            maxvals.append(np.mean(nozero))
                        else:
                            maxvals.append(np.max(nozero))
                
                ltc = maxvals
                    
            all_rvals[:,i,3] = np.squeeze(ltc)
            all_rvals[:,i,2] = [lbl.name for lbl in labels]
            all_rvals[:,i,1] = [model]*len(labels)
            all_rvals[:,i,0] = [subject]*len(labels)
            all_rvals[:,i,4:] = [feat_dict[model]]*len(labels)
            
        rvalscollect.append(all_rvals) 
        
    tmp = np.vstack(rvalscollect)
    tmpreshape = tmp.reshape((tmp.shape[0]*tmp.shape[1]), tmp.shape[2])
    df_rvals = pd.DataFrame(data=tmpreshape,
                            columns=['subject', 'model', 'label', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
    
    # set the features as categorical
    df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']] = df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].astype('category')
    df_rvals['rvalue'] = df_rvals['rvalue'].astype('float')
    df_rvals['nof'] = np.sum(df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].values, axis=1) + 3 # total number of features in the model
    
    if take == None:
        df_rvals.to_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    else:
        df_rvals.to_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-{take}-R2.csv')
        
    del rvalscollect, tmp, tmpreshape
    
# %%  fitting a linear mixed model on each label
def permutation_wrapper(l, df_rvals, n_permutations):
    
    print(l)
    
    # subset the data
    # do not include the subjects that did not have sensors in this area
    dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
            
    if len(dt['subject'].unique()) > 2:
        # not enough data for this parcel
    
        # run a linear mixed model to estimate slopes for each feature
        # with a random intercept for subject
        # and run 1000 permutations of this too
        coef, tvalues, pvalues, h0 = lmer_permutation_test(dt, 
                                                           fmla='rvalue ~ surprisal + entropy + bottomup + topdown', 
                                                           groups='subject',
                                                           n_permutations=n_permutations)
        
        return np.vstack([[l]*4, list(tvalues.index[1:-1]), coef[1:-1].values, tvalues[1:-1].values, pvalues[1:-1].values, [len(dt['subject'].unique())]*4]).T
#%%
for band in ['delta', 'gamma', 'theta']: 
    
    # load the rvalues
    if take == None:
        df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    else:
        df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-{take}-R2.csv')
    
    lnames = df_rvals['label'].unique()
    regression_tvals = []
    
    # loop over the labels       
    for ix, l in enumerate(lnames):
        print(ix, l)
        # subset the data
        # do not include the subjects that did not have sensors in this area
        dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
                
        if len(dt['subject'].unique()) > 2:
            # not enough data for this parcel
        
            # run a linear mixed model to estimate slopes for each feature
            # with a random intercept for subject
            # and run 1000 permutations of this too
            coef, tvalues, pvalues, h0 = lmer_permutation_test(dt, 
                                                               fmla='rvalue ~ surprisal + entropy + bottomup + topdown', 
                                                               groups='subject',
                                                               n_permutations=1000)
    
            regression_tvals.append(np.vstack([[l]*4, list(tvalues.index[1:-1]), 
                                               coef[1:-1].values, tvalues[1:-1].values,
                                               pvalues[1:-1].values, 
                                               [len(dt['subject'].unique())]*4]).T)
            
    df_rtvals = pd.DataFrame(data=np.vstack(regression_tvals),
                             columns=['label', 'feature', 'coef', 'tvalue', 'pvalue', 'nsub'])
    
    # store the t-values and p-values
    # pcoef = permutation coefficients
    df_rtvals.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')

# %% stats on the TRFs now. 
from mne.label import label_sign_flip
from mne.source_estimate import _pca_flip
from mne.stats import permutation_cluster_1samp_test
from collections import defaultdict

# For each label, we take the model that contains the 
# features that are significant.
# goal: in each band, describe information flow across time. 
# to do so, we perform a cluster-based permutation test on the beta time-courses
# in each label.
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)

# first, we load the source materials
# source space for fsaverage
src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')

# then the individual subject info
sources = {}

for subject in SUBJECTS:
    
    if subject == 'sub-09':
        continue
            
    # open the surface info for source level
    surface_info = mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif')
    src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)

    sources[subject] = (surface_info, trans, src)

RFEATURES = {' '.join(sorted(values[3:])): key for key,values in FEATURES.items()}

for band in ['gamma', 'delta', 'theta']:
    
    # load the t-values 
    df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')
    label_trfs = {}
    label_results = {}
    
    for l in labels:
        label = l.name
        
        # check which features significantly contribute to the data in this label
        features = df_rtvals.loc[(df_rtvals['label'] == label) & (df_rtvals['pvalue'] <= 0.05)
                                 & (df_rtvals['tvalue'] > 0), 'feature'].values
            
        if len(features) == 0:
            continue # no significant features or no data
        
        # get the model that contains these features
        model = RFEATURES[' '.join(sorted(features))]
        
        if isinstance(features, str):
            features = [features]
                        
        # load the TRF model & put them in the right format
        label_trfs[label] = {ft: [] for ft in features}
        label_results[label] = {ft: [] for ft in features}
        
        for subject in SUBJECTS:
            
            if subject == 'sub-09':
                continue
            
            fname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF.pkl'
            
            with open(fname, 'rb') as f:
                TRF_model = pickle.load(f)
            
            for idx, feature in enumerate(features):
                # get the individual time course
                ft = TRF_model[feature]
                
                # map into source space
                stc = mne.stc_near_sensors(ft,
                                           sources[subject][1],
                                           subject,
                                           subjects_dir=subjects_dir,
                                           src=sources[subject][2],
                                           verbose=False)
                
                # morph to fsaverage
                morph = mne.compute_source_morph(src=sources[subject][2],
                                                 subject_from=subject,
                                                 subject_to='fsaverage',
                                                 src_to=src_to,
                                                 subjects_dir=subjects_dir,
                                                 verbose=False)
                
                stc = morph.apply(stc)
                
                # get label time-course
                data = mne.extract_label_time_course(stc, l, 
                                                    src=src_to,
                                                    mode=None,
                                                    allow_empty=True,
                                                    verbose=False)[0]
                
                # reduce dimensionality
                flip = label_sign_flip(l, src_to)
                
                # remove all the zeros
                zeroidx = []
                for vertex in range(data.shape[0]):
                    if all(data[vertex,:]) == 0: # all zeros
                        zeroidx.append(vertex)
                
                if len(zeroidx) == data.shape[0]:
                    continue # pp had no sensors in label
                
                if len(zeroidx) > 0:
                    data = np.delete(data, np.array(zeroidx),axis=0)
                    flip = np.delete(flip, np.array(zeroidx),axis=0)
                
                # PCA
                tc = _pca_flip(flip, data)
                
                # add it to the dictionary
                label_trfs[label][feature].append(tc)
                
        # run a one-sample permutation test
        for feat in features:
            
            # only when we have more than 2 pps
            if len(label_trfs[label][feat]) <= 2:
                continue
        
            # make sure dimensions are correct (nsubj, samples)
            ltcs = np.vstack(label_trfs[label][feat])
            T, clusters, pvals, H0 = permutation_cluster_1samp_test(ltcs,
                                                                    threshold = None, # p = 0.05
                                                                    stat_fun=None, # corresponds to stats.ttest_1samp_no_p
                                                                    n_permutations=1000,
                                                                    tail = 0) # both sides
            
            label_results[label][feature] = (T, clusters, pvals, H0)
            
    with open(f'{RES_PATH}/{band}-TRFs.pkl', 'wb') as f:
        pickle.dump(label_trfs,f)
    
    with open(f'{RES_PATH}/{band}-TRFs-clusters.pkl','wb') as f:
        pickle.dump(label_results, f)

# %%
# For each label, we take the model that contains the 
# features that are significant.
# goal: in each band, describe information flow across time. 
# to do so, we perform a cluster-based permutation test on the beta time-courses
# in each label.
labels_combined = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1_combined',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)

# make mapping from one to the other
# Precompute vertex sets for speed
fine_label_sets = {label.name: set(label.vertices) for label in labels}
coarse_label_sets = {label.name: set(label.vertices) for label in labels_combined}

# Initialize dictionary
coarse_to_fine = defaultdict(list)

# Compare sets directly
for coarse_name, coarse_vertices in coarse_label_sets.items():
    for fine_name, fine_vertices in fine_label_sets.items():
        if fine_vertices.issubset(coarse_vertices):
            coarse_to_fine[coarse_name].append(fine_name)

# Convert to normal dict
coarse_to_fine = dict(coarse_to_fine)

# first, we load the source materials
# source space for fsaverage
src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')

# then the individual subject info
sources = {}

for subject in SUBJECTS:
    
    if subject == 'sub-09':
        continue
            
    # open the surface info for source level
    surface_info = mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif')
    src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)

    sources[subject] = (surface_info, trans, src)

RFEATURES = {' '.join(sorted(values[3:])): key for key,values in FEATURES.items()}

for band in ['gamma', 'delta', 'theta']:
    
    # load the t-values 
    df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')
    label_trfs = {}
    label_results = {}
    
    for l in labels_combined:
        label = l.name
        
        features = []
        
        for lb in coarse_to_fine[label]:
        
            # check which features significantly contribute to the data in this label
            ft = df_rtvals.loc[(df_rtvals['label'] == lb) & (df_rtvals['pvalue'] <= 0.05)
                                     & (df_rtvals['tvalue'] > 0), 'feature'].values
            
            for f in ft:
                features.append(f)
            
            if len(features) == 0:
                continue # no significant features or no data
        
        features = list(set(features))
        
        # get the model that contains these features
        model = RFEATURES[' '.join(sorted(features))]
        
        if isinstance(features, str):
            features = [features]
                        
        # load the TRF model & put them in the right format
        label_trfs[label] = {ft: [] for ft in features}
        label_results[label] = {ft: [] for ft in features}
        
        for subject in SUBJECTS:
            
            if subject == 'sub-09':
                continue
            
            fname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF.pkl'
            
            with open(fname, 'rb') as f:
                TRF_model = pickle.load(f)
            
            for idx, feature in enumerate(features):
                # get the individual time course
                ft = TRF_model[feature]
                
                # map into source space
                stc = mne.stc_near_sensors(ft,
                                           sources[subject][1],
                                           subject,
                                           subjects_dir=subjects_dir,
                                           src=sources[subject][2],
                                           verbose=False)
                
                # morph to fsaverage
                morph = mne.compute_source_morph(src=sources[subject][2],
                                                 subject_from=subject,
                                                 subject_to='fsaverage',
                                                 src_to=src_to,
                                                 subjects_dir=subjects_dir,
                                                 verbose=False)
                
                stc = morph.apply(stc)
                
                # get label time-course
                data = mne.extract_label_time_course(stc, l, 
                                                    src=src_to,
                                                    mode=None,
                                                    allow_empty=True,
                                                    verbose=False)[0]
                
                # reduce dimensionality
                flip = label_sign_flip(l, src_to)
                
                # remove all the zeros
                zeroidx = []
                for vertex in range(data.shape[0]):
                    if all(data[vertex,:]) == 0: # all zeros
                        zeroidx.append(vertex)
                
                if len(zeroidx) == data.shape[0]:
                    continue # pp had no sensors in label
                
                if len(zeroidx) > 0:
                    data = np.delete(data, np.array(zeroidx),axis=0)
                    flip = np.delete(flip, np.array(zeroidx),axis=0)
                
                # PCA
                tc = _pca_flip(flip, data)
                
                # add it to the dictionary
                label_trfs[label][feature].append(tc)
                
        # run a one-sample permutation test
        for feat in features:
            
            # only when we have more than 2 pps
            if len(label_trfs[label][feat]) <= 2:
                continue
        
            # make sure dimensions are correct (nsubj, samples)
            ltcs = np.vstack(label_trfs[label][feat])
            T, clusters, pvals, H0 = permutation_cluster_1samp_test(ltcs,
                                                                    threshold = None, # p = 0.05
                                                                    stat_fun=None, # corresponds to stats.ttest_1samp_no_p
                                                                    n_permutations=1000,
                                                                    tail = 0) # both sides
            
            label_results[label][feature] = (T, clusters, pvals, H0)
            
    with open(f'{RES_PATH}/{band}-TRFs-combined.pkl', 'wb') as f:
        pickle.dump(label_trfs,f)
    
    with open(f'{RES_PATH}/{band}-TRFs-clusters-combined.pkl','wb') as f:
        pickle.dump(label_results, f)
        
        


