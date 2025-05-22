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
import mne

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn import linear_model    

from utils import FEATURES
import scipy.stats as stats

# %% open files
band = 'theta'
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/'
trfdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/lambda-error'
subjects_dir = 'C:/Users/slaats/Documents/data/ds003688/derivatives/freesurfer/subjects'
plot_extremes = True
#bads = np.load(f'{resultsdir}/bads.npy')
#bads = np.concatenate([bads, np.array(['sub-09'])])

os.environ["SUBJECTS_DIR"] = subjects_dir

# %% examine r-values for all participants
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')]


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

#%% plotting settings
vlim = 0.015 #max([abs(min(np.concatenate(sensor_coefs)))], max(np.concatenate(sensor_coefs)))

#cmap = plt.get_cmap('coolwarm')
#norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
#sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
#lfig = plt.figure(figsize=plt.figaspect(0.2))
#laxes = [lfig.add_subplot(1,len(feats)+1,i+1, projection='3d') for i in list(range(len(feats)))]
    
# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

# %% loop
# main effects for the features on individual pps MRI
for subject in suitable.participant_id:
        
    if subject == 'sub-09':
        continue
        
 #   if subject in bads:
  #      print(f'Subject {subject} in bads, continuing')
   #     continue

    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif')
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    ppdir = f'{resultsdir}/{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/{subject}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/{subject}/{subject}-trans.fif')
    
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*nsensors
        all_rvals[:,i,0] = [subject]*nsensors
        all_rvals[:,i,3:] = [feat_dict[model]]*nsensors
                
      # linear model
    sensor_coefs = []
    
    for sensor in list(range(nsensors)):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
    
    #vlim = max([abs(min(sensor_array.reshape((nsensors*len(feats))))), max(sensor_array.reshape((nsensors*len(feats))))])
    
   # fig = plt.figure(figsize=plt.figaspect(1/len(feats)))
    surfig,surfax = plt.subplots(figsize=(12,4), ncols=4)
    
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
        
        # turn the values into an evoked
        evokedvals = mne.EvokedArray(data=np.expand_dims(values,1),
                                     tmin=0.0,
                                     info=surface_info)
        
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokedvals,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src
                                   )
        
        cbar = False# True if i == 0 else False
        
        # plot the brain
        brain = mne.viz.plot_source_estimates(stc,
                                              subject,
                                              surface='white',
                                              clim={'kind':'value',
                                                    'lims':[-vlim,0,vlim]},
                                              colormap='coolwarm',
                                              colorbar=cbar,
                                              background='white',
                                              cortex='bone',
                                              )
        
        f = brain.screenshot()
        
        surfax[i].imshow(f)
        surfax[i].set_axis_off()
        surfax[i].set_title(feature)
        
        # also individual features
        featurefig,featureax=plt.subplots(figsize=(5,5))
        featureax.imshow(f)
        featureax.set_axis_off()
        featureax.set_title(f'{subject} - {band} band - {feature}')
        featurefig.savefig(f'{trfdir}/{subject}-{band}-{feature}-R.svg')
        
    plt.tight_layout()
    
    surfig.savefig(f'{trfdir}/{subject}-{band}-maineffects-src.svg')
    
    
# %% let's map onto fsaverage
fsaverages = {feat: [] for feat in feats}

for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
        
 #   if subject in bads:
  #      print(f'Subject {subject} in bads, continuing')
   #     continue
    
    ppdir = f'{resultsdir}/{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif',verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*nsensors
        all_rvals[:,i,0] = [subject]*nsensors
        all_rvals[:,i,3:] = [feat_dict[model]]*nsensors
        
      # linear model
    sensor_coefs = []
    
    for sensor in list(range(nsensors)):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
    
    #vlim = max([abs(min(sensor_array.reshape((nsensors*len(feats))))), max(sensor_array.reshape((nsensors*len(feats))))])
    
   # fig = plt.figure(figsize=plt.figaspect(1/len(feats)))
    surfig,surfax = plt.subplots(figsize=(12,4), ncols=4)
    
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
        
        # turn the values into an evoked
        evokedvals = mne.EvokedArray(data=np.expand_dims(values,1),
                                     tmin=0.0,
                                     info=surface_info)
        
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokedvals,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        

        # N.B. we can morph this to fsaverage
        morph = mne.compute_source_morph(src=src,
                                         subject_from=subject,
                                         subject_to='fsaverage',
                                         src_to=src_to,
                                         subjects_dir=subjects_dir,
                                         verbose=False)
          
        # apply morph
        stc_fsaverage = morph.apply(stc)
        fsaverages[feature].append(stc_fsaverage)
        
        
# %% try to add this all to a single plot
brain = None

for feature,fsavlist in fsaverages.items():
    for fsav in fsavlist:
        
        if brain == None:
            # plot the brain
            brain = mne.viz.plot_source_estimates(fsav,
                                                  'fsaverage',
                                                  surface='white',
                                                  clim={'kind':'value',
                                                        'lims':[-vlim,0,vlim]},
                                                  colormap='coolwarm',
                                                  colorbar=True,
                                                  background='white',
                                                  smoothing_steps=2,
                                                  cortex='bone',
                                                  alpha=0.6
                                                  )
            
        else:
            print('adding data')
            brain.add_data(fsav,
                            fmin=-vlim,
                            fmid=0,
                            fmax=vlim,
                            colormap='coolwarm',
                            smoothing_steps=2,
                            alpha=0.6
                            )
            
    brain = None
            
# %% values for individual models
vlim = 0.2

for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
    
    ppdir = f'{resultsdir}/{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/{subject}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/{subject}/{subject}-trans.fif')
    # surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    # trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
   
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif')
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    surfig,surfax = plt.subplots(figsize=(len(FEATURES)*3,3), ncols=len(FEATURES))
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{ppdir}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        
        alpha =  np.load(f'{ppdir}/{subject}-{band}-{model}-mae-alpha.npy')

        # let's plot the model
        evokval = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                  tmin=0.0,
                                  info=surface_info)
    
    
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokval,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src
                                   )
      
    
        cbar = True if i == 0 else False
        
        # plot the brain
        brain = mne.viz.plot_source_estimates(stc,
                                              subject,
                                              surface='white',
                                              clim={'kind':'value',
                                                    'lims':[-vlim,0,vlim]},
                                              colormap='coolwarm',
                                              colorbar=cbar,
                                              background='white',
                                              cortex='bone',
                                              )
            
        f = brain.screenshot()
        
        surfax[i].imshow(f)
        surfax[i].set_axis_off()
        surfax[i].set_title(f'{model}, {np.round(alpha,2)}')
            
    plt.tight_layout()
        
    surfig.savefig(f'{resultsdir}/{subject}/{subject}-{band}-{model}-R-src.svg')


# %% parcellation analysis
label_rvals = {feat:[] for feat in features}

for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
        
    ppdir = f'{resultsdir}{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    labels = mne.read_labels_from_annot(subject,
                                            parc='aparc',
                                            hemi='lh',
                                            subjects_dir=subjects_dir,
                                            verbose=False)
    
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*nsensors
        all_rvals[:,i,0] = [subject]*nsensors
        all_rvals[:,i,3:] = [feat_dict[model]]*nsensors
        
      # linear model
    sensor_coefs = []
    
    for sensor in list(range(nsensors)):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
        
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
        
        # turn the values into an evoked
        evokedvals = mne.EvokedArray(data=np.expand_dims(values,1),
                                     tmin=0.0,
                                     info=surface_info)
        
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokedvals,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        
        # apply parcellation
        # which one?
        # Destrieux is smaller 2009a, may not be possible
        # then Desikan Kiliany - let's start with that one as a rough indic
                       
        # extract timecourse using PCA
        ltc = mne.extract_label_time_course(stc, labels, src=src,
                                            mode='mean',
                                            allow_empty=True,
                                            verbose=False)
        
        label_rvals[feature].append(ltc)

# %%
# simple t-test per label
for lix,label in enumerate(labels):
    
    for feature in feats:
        
        rdat = []
        nsub = 0
        
        for six in list(range(len(label_rvals[feature]))):
            dt = label_rvals[feature][six][lix][0]
            if dt == 0:
                continue
            else:
                rdat.append(dt)
                nsub += 1
            
        dat = np.asarray(rdat)
        
        if nsub <= 1:
            continue
        
        # ttest
        t, pval = stats.ttest_1samp(dat, 0)
        
        if pval <= 0.05:
            print(f'{band}, {label.name[:-3]}, {feature} ttest outcome: {np.round(t, decimals=3)}, p = {np.round(pval, decimals=3)}. N = {nsub}')
    
# %% parcellation analysis #2, first source, then linear model
# YIELDS EXACTLY THE SAME RESULTS
allcoefs = []

for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
        
    ppdir = f'{resultsdir}{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
    
    labels = mne.read_labels_from_annot(subject,
                                            parc='aparc',
                                            hemi='lh',
                                            subjects_dir=subjects_dir,
                                            verbose=False)
    
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((len(labels), len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        
        # turn the values into an evoked
        evokedvals = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                     tmin=0.0,
                                     info=surface_info)
        
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokedvals,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        
        # apply parcellation
        # which one?
        # Destrieux is smaller 2009a, may not be possible
        # then Desikan Kiliany - let's start with that one as a rough indic
                       
        # extract timecourse using PCA
        ltc = mne.extract_label_time_course(stc, labels, src=src,
                                            mode='mean',
                                            allow_empty=True,
                                            verbose=False)
        
        
        all_rvals[:,i,2] = np.squeeze(ltc)
        all_rvals[:,i,1] = [model]*len(labels)
        all_rvals[:,i,0] = [subject]*len(labels)
        all_rvals[:,i,3:] = [feat_dict[model]]*len(labels)
        
      # linear model
    sensor_coefs = []
    
    for label in list(range(len(labels))):
        rvals_df = pd.DataFrame(data=all_rvals[label,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
    allcoefs.append(sensor_array)
    
# simple t-test per label
for lix,label in enumerate(labels):
    
    for fix,feature in enumerate(feats):
        
        rdat = []
        nsub = 0
        
        for six in list(range(len(label_rvals[feature]))):
            dt = allcoefs[six][lix,fix]
            if dt == 0:
                continue
            else:
                rdat.append(dt)
                nsub += 1
            
        dat = np.asarray(rdat)
        
        if nsub <= 1:
            continue
        
        # ttest
        t, pval = stats.ttest_1samp(dat, 0)
        
        if pval <= 0.05:
            print(f'{band}, {label.name[:-3]}, {feature} ttest outcome: {np.round(t, decimals=3)}, p = {np.round(pval, decimals=3)}. N = {nsub}')

#%% we try HCP MMP parcellation
#mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=subjects_dir, verbose=True)

# %%
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)

label_rvals = {feat:[] for feat in features}

for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
        
    ppdir = f'{resultsdir}{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')
    
    alpha = np.load(f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-alpha.npy')
    
    if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
        src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)
        
    else:
        src = mne.setup_source_space(subject, 
                                     subjects_dir=subjects_dir)
        src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
        
    # dataframe to aggregate the values
    nsensors = surface_info['nchan']  
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
                    
        rfname = f'{trfdir}/{subject}/{subject}-{band}-{model}-mae-R.npy'
        
        try:
            R_model = np.load(rfname)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
     
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*nsensors
        all_rvals[:,i,0] = [subject]*nsensors
        all_rvals[:,i,3:] = [feat_dict[model]]*nsensors
        
      # linear model
    sensor_coefs = []
    
    for sensor in list(range(nsensors)):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
        
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
        
        # turn the values into an evoked
        evokedvals = mne.EvokedArray(data=np.expand_dims(values,1),
                                     tmin=0.0,
                                     info=surface_info)
        
        # now we turn it into a stc
        stc = mne.stc_near_sensors(evokedvals,
                                   trans,
                                   subject,
                                   subjects_dir=subjects_dir,
                                   src=src,
                                   verbose=False
                                   )
        
        # apply parcellation
        # which one?
        # Destrieux is smaller 2009a, may not be possible
        # then Desikan Kiliany - let's start with that one as a rough indic
        # N.B. we can morph this to fsaverage
        morph = mne.compute_source_morph(src=src,
                                         subject_from=subject,
                                         subject_to='fsaverage',
                                         src_to=src_to,
                                         subjects_dir=subjects_dir,
                                         verbose=False)
        
        stc = morph.apply(stc)
                       
        # extract timecourse using PCA
        ltc = mne.extract_label_time_course(stc, labels, src=src_to,
                                            mode='mean',
                                            allow_empty=True,
                                            verbose=False)
        
        label_rvals[feature].append(ltc)

# %% simple t-test per label
# aggregate the tvalues

tvals = {feat: dict.fromkeys(labels) for feat in feats}

for lix,label in enumerate(labels):
        
    for feature in feats:
        
        rdat = []
        nsub = 0
        
        for six in list(range(len(label_rvals[feature]))):
            dt = label_rvals[feature][six][lix][0]
            if dt == 0:
                continue
            else:
                rdat.append(dt)
                nsub += 1
            
        dat = np.asarray(rdat)
        
        if nsub <= 1:
            tvals[feature][label] = None
            continue
        
        # ttest
        t, pval = stats.ttest_1samp(dat, 0)
        
        tvals[feature][label] = (t, pval, nsub)
        
        if pval <= 0.05:
            print(f'{band}, {label.name[:-3]}, {feature} ttest outcome: {np.round(t, decimals=3)}, p = {np.round(pval, decimals=3)}. N = {nsub}')
            
# %% we plot the values on the fsaverage brain
vlim = 4

#alpha = 1

# first create colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# all tvalues
values_for_cmap = [t[0] for labelvals in tvals.values() for t in labelvals.values() if t != None]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
colordict = {t:color for t,color in zip(values_for_cmap,colors)}
bcol = 'white'

## ADD AN EXTRA AXIS FOR THE CBAR
fig,ax=plt.subplots(ncols=5, figsize=(6,3), width_ratios=[1,1,1,1,0.07])

for fix, (feature,labelvals) in enumerate(tvals.items()):
    brain = mne.viz.Brain(
        "fsaverage",
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex="bone",
        background="white",
        views=['lateral', 'medial'],
        size=(800, 1600),
        title=feature,
        silhouette=True
    )
    
   # brain.add_annotation('HCPMMP1', color='white')
      
    for idx,(labinfo,statsinfo) in enumerate(labelvals.items()):
        if labinfo.name == '???-lh':
            # medial wall
            continue
        
        if statsinfo == None:
            continue
        
        else:
            t, pval, nsub = statsinfo
            
            if t == 0:
                # there was no info for this
                continue
            
            else:
            
                if pval > 0.05:
                    alpha = 0.6
                    brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                    brain.add_label(labinfo, color='white', alpha=1, borders=0.5)
                    #bcol = False
                else:
                    alpha = 1 
                    brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=False)
                    brain.add_label(labinfo, color='black', alpha=1, borders=1)
                   
                    
        #        brain.add_label(labinfo, color=colordict[t], alpha=alpha, borders=bcol)
                
        # add the parcels back in
        #brain.add_annotation('HCPMMP1', color='black')
        brain.show_view(row=1,elevation=130) # make sure we see the entorhinal cortex
        
    img = brain.screenshot()
    ax[fix].imshow(img)
    ax[fix].set_axis_off()
    ax[fix].set_title(feature, fontdict={'fontsize': 'small'})

# plot colorbar
plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)

plt.suptitle(band)
plt.tight_layout()
fig.savefig(f'{trfdir}/{band}-rvals-tvals-white-border.svg')
    
# %%

fig,ax=plt.subplots(ncols=5, figsize=(6,3), width_ratios=[1,1,1,1,0.1])
plt.colorbar(sm, cax=ax[-1], label='t-value',aspect=10)

                    
# %%
    
    
    
        # get colors corresponding to values
        colors = sm.to_rgba(values)
        
        # Plot electrode locations with different colors
        ax = fig.add_subplot(1,len(feats)+1,i+1, projection='3d')
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=30, zorder=0, alpha=1)
        
        # plot electrodes in source space
        identity_trans = mne.transforms.Transform('head', 'mri')
        
        #tmpfig = mne.viz.plot_source_estimates
        
        tmpfig = mne.viz.plot_alignment(surface_info, 
                                     trans=identity_trans,
                                    subject=subject,
                                    subjects_dir=subjects_dir,
                                    surfaces=['white'],
                                    coord_frame='mri',
                                    sensor_colors=colors)
        mne.viz.set_3d_view(tmpfig, 180, 90, distance=.4)
        
        xy, im = mne.viz.snapshot_brain_montage(tmpfig, surface_info)  
                
        surfax[i].imshow(im)
        surfax[i].set_axis_off()
        surfax[i].set_facecolor('white')
        
        # option here: plot only 10% highest- and 10% lowest coefficients
        # constrain POS by np.where
        if plot_extremes:
            idx = np.where((sensor_array[:,i] >= np.percentile(sensor_array[:,i], 90))|(sensor_array[:,i] <= np.percentile(sensor_array[:,i], 10)))
            
            edgevalues = sensor_array[idx,i]
            edgecolors = sm.to_rgba(edgevalues[0])
            
            laxes[i].scatter(pos[idx, 0], pos[idx, 1], pos[idx, 2], c=edgecolors, s=10, zorder=0, alpha=0.7)
            laxes[i].set_title(f'{feature}')
        
        else:
            laxes[i].scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=10, zorder=0, alpha=0.7)
            laxes[i].set_title(f'{feature}')
        
        ax.set_title(f'{feature}')
    
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
    ax = fig.add_subplot(1,len(feats)+1, i+2, aspect=200)
    #plt.tight_layout()
    fig.colorbar(sm,label='Coef',cax=ax)
    fig.suptitle(f'{subject}')
    
    fig.savefig(f'{resultsdir}/{subject}/{subject}-{band}-maineffects-electrodes.svg')
    
ax = lfig.add_subplot(1,len(feats)+1, i+2, aspect=200)
lfig.colorbar(sm,label='Coef',cax=ax)
lfig.show()
lfig.savefig(f'{resultsdir}/allsubs-{band}-maineffects-electrodes.svg')
