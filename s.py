# -*- coding: utf-8 -*-
"""
Created on Mon Dec  2 13:14:45 2024

@author: slaats
"""
import pickle
from ieeg import TRF
import os
import mne
import matplotlib.pyplot as plt
import numpy as np

# %% open files
band = 'gamma'

resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development/'
fnames = [f for f in os.listdir(resultsdir) if f.endswith(f'TRF-{band}-main_distributional_topdown_bottomup.pkl')]
rfnames = [f for f in os.listdir(resultsdir) if f.endswith(f'R-{band}-main_distributional_topdown_bottomup.pkl')]

# %% open and viz
all_sensitive_sensors = []
all_highest_rvals = []
for file,rfile in zip(fnames,rfnames):
    fname = f'{resultsdir}/{file}'
    with open(fname, 'rb') as f:
        TRF_model = pickle.load(f)
        
    rfname = f'{resultsdir}/{rfile}'
    with open(rfname, 'rb') as f:
        R_model = pickle.load(f)
    
#    fig,ax=plt.subplots(figsize=(4,4))   
 #   try:
  #      mne.viz.plot_topomap(R_model, TRF_model.info, extrapolate='local',axes=ax, vlim=(-0.4, 0.4))
        
   # except ValueError:
    #    print(rfile[0:6])
     #   continue
    
    # get the top 10% performing sensors
    sensitive_sensors = np.where(R_model >= np.percentile(R_model, 95))[0]
    highest_rvals = R_model[sensitive_sensors]
    
    all_sensitive_sensors.append(sensitive_sensors)
    all_highest_rvals.append(highest_rvals)
    
    
   # TRF_model.plot_all(picks=sensitive_sensors)

# %% check electrode locations
models = []
sensorlist = []
for file in fnames:
    fname = f'{resultsdir}/{file}'
    with open(fname, 'rb') as f:
        TRF_model = pickle.load(f)
    models.append(TRF_model)
    
    # get sensors
    dig = TRF_model.info['dig']
    pos = np.array([d['r'] for d in dig if d['kind'] == mne.io.constants.FIFF.FIFFV_POINT_EEG])  # Extract XYZ positions
     
    sensorlist.append(pos)
    
sensorlist = np.vstack(sensorlist)

# Create a fake montage with all electrodes
montage = mne.channels.make_dig_montage(ch_pos={f"elec{i}": sensorlist[i] for i in range(len(sensorlist))})

# Create a dummy info structure to use for plotting
info = mne.create_info(ch_names=list(montage.ch_names), sfreq=1000, ch_types='eeg')
info.set_montage(montage)

# Plot all electrodes on a single topomap
mne.viz.plot_sensors(info, kind='3d', show_names=False)
   
   # fig,ax = plt.subplots()
    #ax.hist(R_model)

# %% 
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

# Compute pairwise distances between all electrode positions
distance_matrix = cdist(sensorlist, sensorlist)

# Define a threshold for "overlapping" electrodes (e.g., 5 mm)
overlap_threshold = 0.005  # 5 mm in meters
overlapping = np.any((distance_matrix < overlap_threshold) & (distance_matrix > 0), axis=1)

# Create colors: red for overlapping, blue for non-overlapping
colors = np.array(['r' if is_overlap else 'b' for is_overlap in overlapping])

# Plot electrode locations with different colors
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(sensorlist[:, 0], sensorlist[:, 1], sensorlist[:, 2], c=colors, s=30)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.title('Electrode Placements: Overlapping (Red) vs Non-Overlapping (Blue)')
plt.show()

# %% check electrode locations of sensitive sensors
import seaborn as sns
from matplotlib import cm

models = []
sensitivesensorlist = []
for file,sens in zip(fnames,all_sensitive_sensors):
    fname = f'{resultsdir}/{file}'
    with open(fname, 'rb') as f:
        TRF_model = pickle.load(f)
    models.append(TRF_model)
    
    # get sensors
    dig = np.asarray(TRF_model.info['dig'])[sens]
    pos = np.array([d['r'] for d in dig if d['kind'] == mne.io.constants.FIFF.FIFFV_POINT_EEG])  # Extract XYZ positions
     
    sensitivesensorlist.append(pos)
    
sensitivesensorlist = np.vstack(sensitivesensorlist)
rlist = [r for pp in all_highest_rvals for r in pp]

cmap = sns.color_palette('flare', n_colors=len(rlist))
colors = np.asarray(cmap)[np.argsort(rlist)]

# Plot electrode locations with different colors
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(sensorlist[:, 0], sensorlist[:, 1], sensorlist[:, 2], c='black', s=5, zorder=0, alpha=0.2,
           marker='x')

ax.scatter(sensitivesensorlist[:, 0], sensitivesensorlist[:, 1], sensitivesensorlist[:, 2], c=colors,
           s=30, alpha=1, zorder=1)

#fig.colorbar(cm.ScalarMappable(norm='linear', cmap=sns.color_palette('flare',as_cmap=True)), ax=ax)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.title('R values for 10% best performing electrodes')
plt.show()


# %%
# Plot electrode locations with different colors
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d', angle=90)
ax.scatter(sensorlist[:, 0], sensorlist[:, 1], sensorlist[:, 2], c='black', s=10, zorder=0, alpha=0.1)
ax.scatter(sensitivesensorlist[:, 0], sensitivesensorlist[:, 1], sensitivesensorlist[:, 2], c=colors,
           s=30, alpha=1, zorder=1)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.title('R values for 10% best performing electrodes')
plt.show()


# %%
# Create a fake montage with all electrodes
montage = mne.channels.make_dig_montage(ch_pos={f"elec{i}": sensorlist[i] for i in range(len(sensorlist))})

# Create a dummy info structure to use for plotting
info = mne.create_info(ch_names=list(montage.ch_names), sfreq=1000, ch_types='eeg')
info.set_montage(montage)

# Plot all electrodes on a single topomap
mne.viz.plot_sensors(info, kind='3d', show_names=False)
   
   # fig,ax = plt.subplots()
    #ax.hist(R_model)
    
# %% examine r-values for all participants
from utils import FEATURES
import pandas as pd
from sklearn import linear_model    
import matplotlib.colors as mcolors
    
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
laxes = [lfig.add_subplot(1,6,i+1, projection='3d') for i in list(range(5))]
    
for subject in suitable.participant_id:
    
    if subject == 'sub-09':
        continue
    
    trf_files = [f for f in os.listdir(resultsdir) if f.startswith(f'{subject}-TRF-delta')]
    r_files = [f for f in os.listdir(resultsdir) if f.startswith(f'{subject}-R-delta')]
    
    fname = f'{resultsdir}/{trf_files[-1]}'
    with open(fname, 'rb') as f:
        TRF_model = pickle.load(f)
            
        #TRF_model.plot_all()
            
    rfname = f'{resultsdir}/{r_files[-1]}'
    with open(rfname, 'rb') as f:
        R_model = pickle.load(f)
        
    """
      #  fig,ax=plt.subplots(ncols=2, figsize=(6,4))   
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
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c='black', s=30, zorder=0, alpha=0.8)
    
    #fig.colorbar(cm.ScalarMappable(norm='linear', cmap=sns.color_palette('flare',as_cmap=True)), ax=ax)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title(f'10% best performing electrodes for participant {subject}')
    plt.show()
    fig.savefig('{subject}-10percent-best-electrodes.svg')
    
    #% aggregate the values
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
    
    # Plot electrode locations with different colors
    #fig = plt.figure()
    #ax = fig.add_subplot(111, projection='3d')
    #ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c='black', s=30, zorder=0, alpha=0.8)
    
    #fig.colorbar(cm.ScalarMappable(norm='linear', cmap=sns.color_palette('flare',as_cmap=True)), ax=ax)
    
    #ax.set_xlabel('X')
    #ax.set_ylabel('Y')
    #ax.set_zlabel('Z')
    #plt.title(f'Electrodes for participant {subject}')
    #plt.show()
    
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
            
        reg = linear_model.LinearRegression()
        
        reg.fit(rvals_df[['surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner']], rvals_df['rvalue'])
        
        sensor_coefs.append(reg.coef_)
    
    # now we convert to an array and plot the coefficients for each feature

    sensor_array = np.vstack(sensor_coefs)   
    fig = plt.figure(figsize=plt.figaspect(0.15))
    #gs = fig.add_gridspec(51,1)
    
    for i,feature in enumerate(['surprisal', 'entropy', 'bottomup', 'topdown', 'leftcorner']):
        
        values = sensor_array[:,i]
    
        # get colors corresponding to values
        colors = sm.to_rgba(values)
        
        # Plot electrode locations with different colors
        #fig = plt.figure()
        ax = fig.add_subplot(1,6,i+1, projection='3d')
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=30, zorder=0, alpha=1)
        laxes[i].scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=colors, s=10, zorder=0, alpha=0.7)
        laxes[i].set_title(f'{feature}')
        
        ax.set_title(f'{feature}')
    
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
    ax = fig.add_subplot(1,6, i+2, aspect=200)
    fig.colorbar(sm,label='Coef',cax=ax)
    fig.suptitle(f'{subject}')
    #fig.tight_layout()
    #fig.show()
    fig.savefig(f'{resultsdir}/{subject}-maineffects-electrodes.svg')
    
ax = lfig.add_subplot(1,6, i+2, aspect=200)
lfig.colorbar(sm,label='Coef',cax=ax)
lfig.savefig(f'{resultsdir}allsubs-maineffects-electrodes.svg')


