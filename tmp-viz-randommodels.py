# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 14:29:30 2025

@author: slaats
"""
from ieegTRFs.ieeg import *
from ieegTRFs.config import *
import mne
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import seaborn as sns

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

# %% example subjects
subs = ['sub-03']
band = 'gamma'
model = 'split_distributional_bottomup_surprisal_topdown'
lbl = [l for l in labels if l.name == 'L_A5_ROI-lh'][0]
#split_fts = ['topdown_high_surprisal', 'topdown_low_surprisal']

rand_results = []
rand_results_rev = []
for subject in subs:
    sub_rand = Parallel(n_jobs=-1, prefer='threads')(delayed(load_trf)(
        subject, band, model, is_random=True, randi=randi, is_reversed=False
    ) for randi in range(100))
    
    rand_results.append(sub_rand)
    
    sub_rand_rev = Parallel(n_jobs=-1, prefer='threads')(delayed(load_trf)(
        subject, band, model, is_random=True, randi=randi, is_reversed=True
    ) for randi in range(100))
    
    rand_results_rev.append(sub_rand_rev)
    
# %%
fig,ax=plt.subplots()

for trf in sub_rand:
    ax.plot(np.mean(trf[:, -2, :], axis=-1), color = 'teal', alpha=0.1)
    ax.plot(np.mean(trf[:, -1, :], axis=-1), color = 'darkorange', alpha=0.1)
    

# %%     
cols = sns.color_palette('Spectral', n_colors=len(sub_rand))

for subi,(res,rres) in enumerate(zip(rand_results, rand_results_rev)):
    #fig,ax=plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(8,4))
    for ix,(trf, trfr) in enumerate(zip(res,rres)):
        
        if ix in [0, 9, 19, 29, 39, 49, 59, 69, 79, 89]:
            fig,ax=plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(8,4))
            
        
        
        ax[0].plot(np.mean(trf[:,-2,:],axis=-1), color=cols[ix],alpha=0.1, ls='dotted') 
        ax[0].plot(np.mean(trf[:,-1,:],axis=-1), color=cols[ix],alpha=0.1)
        ax[0].set_title('Original')
        ax[0].set_xlabel('Sample (128 Hz)')
        ax[0].set_ylabel('Coef. (a.u.)')
        
        ax[1].plot(np.mean(trfr[:,-2,:],axis=-1), color=cols[ix],alpha=0.1, ls='dotted') 
        ax[1].plot(np.mean(trfr[:,-1,:],axis=-1), color=cols[ix],alpha=0.1)
        ax[1].set_title('Reversed')
        ax[1].set_xlabel('Sample (128 Hz)')
       
    leg = plt.legend(['Penultimate feature', 'Ultimate feature'], frameon=False)
    
    for lh in leg.legend_handles: 
        lh.set_alpha(1)
            
    plt.suptitle(f'Example effect of feature position on TRF\n({subs[subi]}, {band} band, topdown by surprisal)')
    sns.despine()
    plt.tight_layout()
        
 #   fig.savefig(f'{FIG_PATH}/SUPPLEMENTARY-example-feature-position-{subi}.svg')
                            
#%% after re-doing the models
import pickle
subject = 'sub-03'
band = 'delta'
model = 'split_distributional_surprisal_topdown'
fname = f'{subject}-{band}-{model}_random-R2-TRF.pkl'


with open(f'C:/Users/slaats/Desktop/{fname}', 'rb') as f:
    sub_rand = pickle.load(f)

# %% let's plot it!

fig,ax=plt.subplots(figsize=(5,3))
for trf in sub_rand:
    ax.plot(np.mean(trf[:,-2,:],axis=-1), color='teal',alpha=0.4) 
    ax.plot(np.mean(trf[:,-1,:],axis=-1), color='darkorange',alpha=0.4)
    ax.set_xlabel('Sample (128 Hz)')
    ax.set_ylabel('Coef. (a.u.)')
    
leg = plt.legend(['Penultimate feature', 'Ultimate feature'], frameon=False)

for lh in leg.legend_handles: 
    lh.set_alpha(1)
    
sns.despine()
plt.tight_layout()
    

                        