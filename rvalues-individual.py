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
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/'
remove_leftcorner = True
plot_extremes = True

# %% examine r-values for all participants
feats = ['surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner']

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

if remove_leftcorner:
    feats.remove('leftcorner')

# feature matrix
feat_dict = dict.fromkeys(FEATURES)

for model,features in FEATURES.items():
    feat_vector = np.zeros((5))
    if 'surprisal' in features:
        feat_vector[0] = 1
    if 'entropy' in features:
        feat_vector[1] = 1
    if 'bottomup' in features:
        feat_vector[2] = 1
    if 'topdown' in features:
        feat_vector[3] = 1
    if 'leftcorner' in features:
        feat_vector[4] = 1
        
    feat_dict[model] = feat_vector
    
vlim = 0.04 #max([abs(min(np.concatenate(sensor_coefs)))], max(np.concatenate(sensor_coefs)))

cmap = plt.get_cmap('coolwarm')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
lfig = plt.figure(figsize=plt.figaspect(0.2))
laxes = [lfig.add_subplot(1,len(feats)+1,i+1, projection='3d') for i in list(range(len(feats)))]
    
for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
    
    trf_files = [f for f in os.listdir(resultsdir) if f.startswith(f'{subject}-TRF-{band}')]
    r_files = [f for f in os.listdir(resultsdir) if f.startswith(f'{subject}-R-{band}')]
    
    if (len(trf_files) != 32) or (len(r_files) != 32):
        print(f'{subject} has not finished. Please wait.')    
        continue
    
    fname = f'{resultsdir}/{trf_files[-1]}'
    with open(fname, 'rb') as f:
        TRF_model = pickle.load(f)
            
        #TRF_model.plot_all()
            
    rfname = f'{resultsdir}/{r_files[-1]}'
    with open(rfname, 'rb') as f:
        R_model = pickle.load(f)
        

       #fig,ax=plt.subplots(ncols=2, figsize=(6,4))   
       # plt.suptitle(file.split('-')[-1][:-4])
        
       # ax[0].hist(R_model)
        
     #   try:
      #      mne.viz.plot_topomap(R_model, TRF_model.info, extrapolate='local',axes=ax[1], vlim=(-0.3, 0.3))
          
       # except ValueError:
        #    print(rfile[0:6])
         #   continue
        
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
        
    # aggregate the values
    all_rvals = np.zeros((len(pos), len(FEATURES.keys()), len(FEATURES['main_distributional_syntax'])), dtype='object')
    
    # loop over the models
    for i,rfile in enumerate(r_files):
                
        rfname = f'{resultsdir}/{rfile}'
        with open(rfname, 'rb') as f:
            R_model = pickle.load(f)
        
        model = rfile.split('-')[-1][:-4]
        rvals = R_model.copy()
        all_rvals[:,i,2] = rvals
        all_rvals[:,i,1] = [model]*len(pos)
        
        all_rvals[:,i,0] = [subject]*len(pos)
    
        all_rvals[:,i,3:] = [feat_dict[model]]*len(pos)
        
    # linear model
    sensor_coefs = []
    
    for sensor in list(range(len(pos))):
        rvals_df = pd.DataFrame(data=all_rvals[sensor,:,:], columns=['subject', 'model', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner'])
        
        if remove_leftcorner:
            rvals_df = rvals_df.loc[rvals_df['leftcorner'] == 0]
            feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
        
        reg = linear_model.LinearRegression()
        reg.fit(rvals_df[feats], rvals_df['rvalue'])
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature
    sensor_array = np.vstack(sensor_coefs)   
    fig = plt.figure(figsize=plt.figaspect(1/len(feats)))
    
    for i,feature in enumerate(feats):
        
        values = sensor_array[:,i]
    
        # get colors corresponding to values
        colors = sm.to_rgba(values)
        
        # Plot electrode locations with different colors
        ax = fig.add_subplot(1,len(feats)+1,i+1, projection='3d')
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=30, zorder=0, alpha=1)
        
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
    
    if remove_leftcorner:
        fig.savefig(f'{resultsdir}/{subject}-{band}-maineffects-electrodes-nolc.svg')
    else: 
        fig.savefig(f'{resultsdir}/{subject}-{band}-maineffects-electrodes.svg')
    
ax = lfig.add_subplot(1,len(feats)+1, i+2, aspect=200)
lfig.colorbar(sm,label='Coef',cax=ax)
if remove_leftcorner:
    lfig.savefig(f'{resultsdir}allsubs-{band}-maineffects-electrodes-nolc.svg')
else:
    lfig.savefig(f'{resultsdir}allsubs-{band}-maineffects-electrodes.svg')

