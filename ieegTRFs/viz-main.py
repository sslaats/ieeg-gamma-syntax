# -*- coding: utf-8 -*-
"""
Created on Tue May  6 15:15:44 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import mne
import scipy

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from ieegTRFs.config import *
from ieegTRFs.utils import lag_span

subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ["SUBJECTS_DIR"] = subjects_dir

mode = None
take = None #'mean'

# Reconstruction accuracy visualisation
groupreg = False
permutation = True

if groupreg:
    coeftype = 'g'
    vlim = 10
elif groupreg == False:
    coeftype = 'i'
    vlim = 4
    
if permutation:
    coeftype = 'p'
    vlim = 10

labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)
labelnames = [lbl.name for lbl in labels]

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# %% 
for band in ['nelson-gamma', 'delta', 'theta']:
    if take != None:
        df = pd.read_csv(f'{RES_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-{take}-R2.csv')
    else:
        df = pd.read_csv(f'{RES_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-R2.csv')

    # map the t-values onto the colormap
    values_for_cmap = [float(t) for t in df['tvalue'].values]
    values_for_cmap.sort()

    # get colors corresponding to values
    colors = sm.to_rgba(values_for_cmap)

    # create a proper mapping
    colordict = {t:color for t,color in zip(values_for_cmap,colors)}
    bcol = 'white'
    
    # create frame
    fig,ax=plt.subplots(ncols=5, figsize=(6,3), width_ratios=[1,1,1,1,0.07])

    for fix, feature in enumerate(df['feature'].unique()):
        sub_df = df.loc[df['feature'] == feature]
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
          
        for idx,row in sub_df.iterrows():
            labelname = row['label']
            labinfo = labels[labelnames.index(labelname)]
            
            if labelname == '???-lh':
                # medial wall?
                continue
            
            t = float(row['tvalue'])
            pval = float(row['pvalue'])
            nsub = float(row['nsub'])
              
        
            if pval > 0.05:
                alpha = 0.8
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
        ax[fix].imshow(img)
        ax[fix].set_axis_off()
        ax[fix].set_title(feature, fontdict={'fontsize': 'small'})
    
    # plot colorbar
    plt.colorbar(sm, cax=ax[-1], label='t-value', shrink=0.5)
    
    plt.suptitle(band)
    plt.tight_layout()
    if take != None:
        fig.savefig(f'{FIG_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-{take}-R2.svg')
    else:
        fig.savefig(f'{FIG_PATH}/{band}-rvals-{coeftype}coef-tvalues-{str(mode)}-R2.svg')
        
 # %% the TRFs
src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
RFEATURES = {' '.join(sorted(values[3:])): key for key,values in FEATURES.items()}
 
for band in ['nelson-gamma', 'delta', 'theta']:
    
    if band == 'nelson-gamma':
        multiply = 150000
    else:
        multiply = 100000
    
    # load the rvals
    df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')
    
    # load the trfs
    with open(f'{RES_PATH}/{band}-trfs-src.pkl', 'rb') as f:
        src_trfs = pickle.load(f)
    
    # make a montage for the vertices for center of mass
    coms = [l.center_of_mass() for l in labels[1:]] # these are the vertices
    coords = src_to[0]['rr'][coms]
    ch_names = [l.name for l in labels[1:]]
    
    fids = mne.coreg.get_mni_fiducials(subject='fsaverage', subjects_dir=subjects_dir)
    
    montage = mne.channels.make_dig_montage(ch_pos={name:coord for name,coord in zip(ch_names, coords)},
                                            lpa=fids[0]['r'],rpa=fids[-1]['r'],nasion=fids[1]['r'],
                                            coord_frame='mri')
    #montage.add_mni_fiducials(subjects_dir)
    
    # temporary info object
    minfo = mne.create_info(ch_names=ch_names, ch_types='ecog', sfreq=128)
    minfo = minfo.set_montage(montage)
    
    fig = mne.viz.plot_alignment(info=minfo, trans='fsaverage', subject='fsaverage',
                           surfaces='pial', coord_frame='head')
    
    mne.viz.set_3d_view(fig, azimuth=180, elevation=70, focalpoint="auto", distance="auto")
    
    xy, im = mne.viz.snapshot_brain_montage(fig, minfo)
    x_line = np.linspace(-0.05 * im.shape[0], 0.05 * im.shape[0], 
                         src_trfs['main_surprisal'][0]['surprisal'].shape[1])
    for ft in ['topdown', 'bottomup', 'surprisal', 'entropy']:
        
        xy_pts = np.vstack([xy[ch] for ch in minfo["ch_names"]])
        
        # create the figure of the brain with the electrode positions
        figure, ax = plt.subplots(figsize=(5, 5))
        ax.set_title(f"{ft} TRF over time ({band})", size="large")
        ax.imshow(im)
        ax.set_axis_off()
        
        for idx,l in enumerate(labels):
            if l.name == '???-lh':
                continue
                
            x,y = xy[l.name]
            
            # get the model for the label
            # check which features significantly contribute to the data in this label
            features = df_rtvals.loc[(df_rtvals['label'] == l.name) & (df_rtvals['pvalue'] <= 0.05)
                                     & (df_rtvals['tvalue'] > 0), 'feature'].values
            
            if len(features) > 0:
                #print(features)
                if ft in features:
                    
                    # get the model that contains these features
                    mdl = RFEATURES[' '.join(sorted(features))]
                
                    # get the data for this model, feature, and label
                    tmp_trf = [src_trfs[mdl][i][ft][idx,:] for i,_ in enumerate(SUBJECTS)]
                    tmp_trf = np.array([tc for tc in tmp_trf if not all(tc) == 0]) # remove time-courses that are all zero
                
                    if len(tmp_trf) == 0:
                        # for some unclear reason, no participant had data in this 
                        print('no data', l.name, ft)
                        continue
                        
                    # here, we plot the time-courses
                    # we try the grand average +- SEM first
                    # we have to scale the values to be visible on the figure
                    sem = scipy.stats.sem(tmp_trf, axis=0) * multiply
                    mn = np.mean(tmp_trf, axis=0) * multiply
                    ax.plot(x_line + x, np.zeros(len(x_line))+y, linewidth = 0.3, color='black')
                    ax.plot(100*[x_line[0]+x], np.linspace(-20, 20, 100)+y, linewidth=0.3, color='black')
                    ax.plot(x_line + x, mn + y, linewidth=0.7, color='tomato')
                    
                
 # %%
 
 
 
combined = False

if combined:
    labels = mne.read_labels_from_annot('fsaverage',
                                        parc='HCPMMP1_combined',
                                        hemi='lh',
                                        subjects_dir=subjects_dir,
                                        verbose=False)
else:
    labels = mne.read_labels_from_annot('fsaverage',
                                        parc='HCPMMP1',
                                        hemi='lh',
                                        subjects_dir=subjects_dir,
                                        verbose=False)
labelnames = [l.name for l in labels]

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# label-to-color mapping
colors = sns.color_palette('Spectral', n_colors=len(labelnames))
label_to_color = {l:c for l,c in zip(labelnames, colors)}

for band in ['nelson-gamma', 'delta', 'theta']: #

    if combined:
    
        with open(f'{RES_PATH}/{band}-TRFs-combined.pkl', 'rb') as f:
            TRFs = pickle.load(f)
        
        with open(f'{RES_PATH}/{band}-TRFs-clusters-combined.pkl', 'rb') as f:
            TRF_clusters = pickle.load(f)
            
    else:
        with open(f'{RES_PATH}/{band}-TRFs.pkl', 'rb') as f:
            TRFs = pickle.load(f)
        
        with open(f'{RES_PATH}/{band}-TRFs-clusters.pkl', 'rb') as f:
            TRF_clusters = pickle.load(f)
    
    for feature in ['surprisal', 'entropy', 'topdown', 'bottomup']:
        
        # extract the labels that have this feature
        rellabels = [label for label, feats in TRFs.items() if feature in feats]
        
        if '???-lh' in rellabels:
            
            rellabels.remove('???-lh')
        
        fig,axes = plt.subplots(nrows=len(rellabels),
                                figsize=(6,len(rellabels)*2),
                                sharex=True,
                                sharey=True)
        
        for lix,(ax,label) in enumerate(zip(axes, rellabels)):
            
            if label == '???-lh':
                continue
            
            ax.set_xmargin(0)       
            
            waves = TRFs[label][feature]
            
            mwaves = np.mean(waves, axis=0)
            swaves = np.std(waves, axis=0)
            
            ax.plot(times, mwaves, color=label_to_color[label])
            ax.fill_between(times, y1=mwaves-swaves, y2=mwaves+swaves, alpha=0.5, color=label_to_color[label])
            ax.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.5)
            
            if len(TRF_clusters[label][feature]) > 0:

                T, clusters, pvals, H0 = TRF_clusters[label][feature]          

                if any(pvals < 0.05):

                    sign_pvals = np.where(pvals <= 0.05)[0]
                    
                    if len(sign_pvals) > 1:
                        # flatten the clusters
                        sign_times = []
                        for pix in sign_pvals:
                            sign_times.append(clusters[pix][0])
                        sign_times = np.concatenate(sign_times)
                        
                    else:
                        sign_times = clusters[sign_pvals[0]][0]
                        
                    sign_filter = np.zeros((len(times)))
                    sign_filter[:] = np.nan
                    sign_filter[sign_times] = 1
                                
                    ax.plot(times, sign_filter*0+0.02,
                            transform=ax.get_xaxis_transform(), color='k', lw=4)
                    
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Coef. (a.u.)')
            
            ax.set_title(f'{label}')
        sns.despine()
        plt.tight_layout()
        plt.suptitle(f'{feature} in {band}')
        
        if combined:
            fig.savefig(f'{FIG_PATH}/{band}-TRF-{feature}-combined.svg')
        else:
            fig.savefig(f'{FIG_PATH}/{band}-TRF-{feature}.svg')
                      
        
        