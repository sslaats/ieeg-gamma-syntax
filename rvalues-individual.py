# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 10:36:02 2025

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

# %% open files
band = 'gamma'
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/'
subjects_dir = 'C:/Users/slaats/Documents/data/ds003688/derivatives/freesurfer/subjects'
plot_extremes = True
bads = np.load(f'{resultsdir}/bads.npy')
bads = np.concatenate([bads, np.array(['sub-09'])])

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
vlim = 0.02 #max([abs(min(np.concatenate(sensor_coefs)))], max(np.concatenate(sensor_coefs)))

cmap = plt.get_cmap('coolwarm')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
lfig = plt.figure(figsize=plt.figaspect(0.2))
laxes = [lfig.add_subplot(1,len(feats)+1,i+1, projection='3d') for i in list(range(len(feats)))]
    
# loop
for subject in suitable.participant_id:
        
    if subject in bads:
        print(f'Subject {subject} in bads')
            
    ppdir = f'{resultsdir}/{subject}'
    
    # surface info
    surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
    # dataframe to aggregate the values
    # load one of the R-values to obtain number of sensors
    try: 
        tmp = np.load(f'{ppdir}/{subject}-{band}-main_null-R.npy')
    except FileNotFoundError:
        print(f'{subject}: main_null in {band} band does not exist')
        continue
    
    nsensors = tmp.shape[0]
    del tmp
    
    all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')
    
    for i,(model,features) in enumerate(FEATURES.items()):
    
        fname = f'{ppdir}/{subject}-{band}-{model}-TRF.pkl'
        try:
            with open(fname, 'rb') as f:
                TRF_model = pickle.load(f)
        except FileNotFoundError:
            print(f'{subject}: {model} in {band} band does not exist')
            continue
            
            #TRF_model.plot_all()
                
        rfname = f'{ppdir}/{subject}-{band}-{model}-R.npy'
        R_model = np.load(rfname)
            
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*nsensors
        
        all_rvals[:,i,0] = [subject]*nsensors
    
        all_rvals[:,i,3:] = [feat_dict[model]]*nsensors
        
     
        
        # let's take the 10% best performing sensors in the maximum model
        single_subject_sensitive_sensors = np.where(R_model >= np.percentile(R_model, 90))[0]
        
        # Plot where these are
        dig = np.asarray(TRF_model.info['dig'])[single_subject_sensitive_sensors]
        pos = np.array([d['r'] for d in dig if d['kind'] == mne.io.constants.FIFF.FIFFV_POINT_EEG])  # Extract XYZ positions
        
    # Plot electrode locations with different colors
    #figr = plt.figure()
    #ax = figr.add_subplot(111, projection='3d')
    #ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c='black', s=30, zorder=0, alpha=0.8)
    
    #fig.colorbar(cm.ScalarMappable(norm='linear', cmap=sns.color_palette('flare',as_cmap=True)), ax=ax)
    #ax.set_xlabel('X')
    #ax.set_ylabel('Y')
    #ax.set_zlabel('Z')
    #plt.title(f'10% best performing electrodes for participant {subject}')
    #plt.show()
    #fig.savefig(f'{resultsdir}/{subject}-10percent-best-electrodes.svg')
    
    #% aggregate the values
    """
    all_rvals = np.zeros((len(single_subject_sensitive_sensors), len(FEATURES.keys()), len(FEATURES['main_distributional_syntax'])), dtype='object')
    
    # loop over the models
    for i,rfile in enumerate(r_files):
                
        rfname = f'{resultsdir}/{rfile}'
        with open(rfname, 'rb') as f:
            R_model = pickle.load(f)
        
        model = rfile.split('-')[-1][:-4]
        rvals = R_model[single_subject_sensitive_sensors]
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*len(single_subject_sensitive_sensors)
        all_rvals[:,i,0] = [subject]*len(single_subject_sensitive_sensors)
        all_rvals[:,i,3:] = [feat_dict[model]]*len(single_subject_sensitive_sensors)

    sensor_coefs = []
    
    for sensor in list(range(len(single_subject_sensitive_sensors))):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner'])
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[['surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner']], rvals_df['rvalue'])
        sensor_coefs.append(np.concatenate([np.asarray([sensor]), reg.coef_]))
        """
    #  let's repeat this for all electrodes
    dig = np.asarray(TRF_model.info['dig'])
    pos = np.array([d['r'] for d in dig if d['kind'] == mne.io.constants.FIFF.FIFFV_POINT_EEG])  # Extract XYZ positions
            
    # linear model
    sensor_coefs = []
    
    for sensor in list(range(nsensors)):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
                
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs)   
    fig = plt.figure(figsize=plt.figaspect(1/len(feats)))
    
    surfig,surfax = plt.subplots(figsize=(12,4), ncols=4)
    
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
    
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

# %% test source space plot
info = TRF_model.info

fig = mne.viz.plot_alignment(info,
                     subject=subject,
                     subjects_dir = subjects_dir,
                     surfaces=['pial'],
                     coord_frame='head',
                     sensor_colors=colors)
