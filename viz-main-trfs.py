# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 14:20:12 2026

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.stats import lmer_permutation_test
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import _rgb, lag_span
import mne
import statsmodels.formula.api as smf
import seaborn as sns

from joblib import Parallel, delayed
import tqdm

import imageio.v3 as iio

import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from matplotlib.lines import Line2D

times = lag_span(-0.1, 1.0, 128) / 128

surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}
src = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

pd.options.mode.chained_assignment = None
#SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
import matplotlib.pyplot as plt

def check_plotted_verts(coord=int(), plotted_coords=list()):
    if coord in plotted_coords:
        coord += 1
        return check_plotted_verts(coord,plotted_coords)
    else:
        return coord

#%% settings
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
band = 'nelson-gamma'

# good nelson-gamma settings: peak_window_time = 0.100; prominence = True, number_of_verts = 5, peak_space_s = 0.05, smooth = True, vlim = 0.002
# (good?) delta settings:peak_window_time = 0.100; prominence = True, number_of_verts = 5, peak_space_s = 0.05, smooth = False, vlim = 0.002
    
peak_window_time = 0.100 # seconds; size of the window to search for neighboring electrodes peaking
peak_window = np.round(peak_window_time*128) # samples
prominence= True
number_of_verts = 5 # how many neighboring vertices should peak within a 100-ms window?
peak_space_s = 0.03 # seconds
smooth = True # do we want to smooth the signal yes/no? Smooths with 50ms window
filter_type = 'gaussian' # or 'gaussian'

vlim = 0.002 # for plotting the coefficients on the brain

# load the reconstruction accuracy values
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')

feature_trfs = {ft: [] for ft in feats}
feature_trfs_id = {ft: [] for ft in feats}

# temporal smoothing window with a std of 50 milliseconds
raw_win = scipy.signal.windows.gaussian(128, std=0.05*128)
win = raw_win / raw_win.sum()

# all used vertices for color mapping and indexing
# there are only 801 unique vertices in use (out of 1377 electrodes)
# so vertex index does not work. we must create a dataframe with all electrode positions
electrode_list = []
for subj,df in electrode_positions.items():
    
    df['subject'] = [subj]*len(df)
    x,y,z = src[0]['rr'][df['vert'].values].T
    df['x'] = x
    df['y'] = y
    df['z'] = z
    electrode_list.append(df)

electrode_df = pd.concat(electrode_list)
colors = _rgb(electrode_df['x'], electrode_df['y'], electrode_df['z'])
electrode_df['r'] = colors[:,0]
electrode_df['g'] = colors[:,1]
electrode_df['b'] = colors[:,2]

electrode_df.reset_index(inplace=True)

# loading all the TRFs etc
# use the R2-values to extract the time-courses
fig,axes = plt.subplots(nrows=4, figsize=(6,9),sharex=True,sharey=True)
for ft,ax in zip(feats,axes):
    ax.margins(x=0)
    ax.set_title(ft)
    
all_coefs = []

feats_per_electrode = {} # this dictionary collects the model that has all the significant features
    
for subject in SUBJECTS:
    subdf = df_rvals.loc[df_rvals['subject']==subject]
    sublocs = electrode_df.loc[electrode_df['subject'] == subject]
    
    feats_per_electrode[subject] = {}
    
    for electrode in subdf['ch_name'].unique():
        # get xyz from electrode positions
        vert = sublocs.loc[sublocs['ch_name'] == electrode, 'vert'].values[0]
        color = sublocs.loc[sublocs['ch_name'] == electrode, ['r','g', 'b']].values[0]
        
        elecdf = subdf.loc[subdf['ch_name'] == electrode]
        
        # significant features
        signi_feats = elecdf.loc[(elecdf['coef']>0)&(elecdf['pvalue'] <= 0.05), 'feature'].values
        
        # store the features in a separate dictionary for later
        feats_per_electrode[subject][electrode] = list(signi_feats)
        
        # get the model that has only the significant features
        model = [mdl for mdl,features in FEATURES.items() if sorted(features[3:]) == sorted(signi_feats)][0]   

        # load the TRF itself
        trf = load_trf(subject, band, model, is_random=False)
        
        for feature in elecdf['feature'].unique():
            
            ix = feats.index(feature)
                        
            if (elecdf.loc[elecdf['feature'] == feature, 'coef'].values > 0)&(elecdf.loc[elecdf['feature'] == feature, 'pvalue'].values <= 0.05):
                    
                    # get this feature
                    try:
                        evok = trf[feature]
                    except KeyError:
                        print(f'{feature} not present in best model {model} for sensor {electrode} of subject {subject}')
                        print(elecdf.loc[elecdf['feature'] == feature, 'coef'].values)
                        
                    ch_trf = evok.copy().pick([electrode])
                    
                    if smooth:
                        
                        if filter_type == 'gaussian':
                            dt = np.apply_along_axis(np.convolve, 1, ch_trf.data, win, 'same')
                            
                        elif filter_type == 'savgol':
                            
                            dt = scipy.signal.savgol_filter(ch_trf.data, window_length=6, polyorder=3, axis=1)
                            
                        ch_trf.data = dt
                                            
                    feature_trfs[feature].append(ch_trf)
                    feature_trfs_id[feature].append((subject, electrode, vert, ch_trf))
                    
                    axes[ix].plot(ch_trf.times, ch_trf.data[0,:], color=color, lw=1, alpha=0.4)

                    all_coefs.append(ch_trf.data)
                    
# save the TRFs all together
if smooth:
    with open(f'{DATA_PATH}/derivatives/preprocessed/{band}-signi-TRFs-{filter_type}.pkl', 'wb') as f:
        pickle.dump(feature_trfs_id, f)
else:
    with open(f'{DATA_PATH}/derivatives/preprocessed/{band}-signi-TRFs.pkl', 'wb') as f:
        pickle.dump(feature_trfs_id, f)
          
#%% plot                      
# create a coefficient color mapping for the brain plots
all_coefs = np.squeeze(np.hstack(all_coefs))

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map coefficients onto the colormap
values_for_cmap = all_coefs.copy()
values_for_cmap.sort()

# get colors corresponding to values
coef_colors = sm.to_rgba(values_for_cmap)

# create a proper mapping
coef_colordict = {t:color for t,color in zip(values_for_cmap,coef_colors)}

# peak plot per feature
# per feature, get the peaks and troughs; find out which lags have many peaks
allpeaks = pd.DataFrame(columns=['feature', 'subject', 'ch_name', 'peak', 'prominence', 'peak_type'])
plt.rcParams['font.size'] = 22

for feature,trfs in feature_trfs.items():
    
    for tmp_trf in trfs:
        ch_name = tmp_trf.info['ch_names'][0]
        subj = tmp_trf.info['subject_info']['his_id']
        
        # peaks first
        peaks = scipy.signal.find_peaks(np.squeeze(tmp_trf.data))[0]
        prominences = scipy.signal.peak_prominences(np.squeeze(tmp_trf.data), peaks)[0]
        
        for pk, pr in zip(peaks, prominences):
            
            tmpdata = [feature, subj, ch_name, pk, pr, 'peak']
            tmpdf = pd.DataFrame(data=np.expand_dims(np.array(tmpdata), 0),columns=['feature', 'subject', 'ch_name', 'peak', 'prominence', 'peak_type'])
            
            if len(allpeaks) == 0:
                allpeaks = tmpdf.copy()
            else:
                allpeaks = pd.concat([allpeaks, tmpdf])
                
        # then the troughs
        troughs = scipy.signal.find_peaks(-np.squeeze(tmp_trf.data))[0]
            
        tprominences = scipy.signal.peak_prominences(-np.squeeze(tmp_trf.data), troughs)[0]
        
        for pk, pr in zip(troughs, tprominences):
            
            tmpdata = [feature, subj, ch_name, pk, pr, 'trough']
            tmpdf = pd.DataFrame(data=np.expand_dims(np.array(tmpdata), 0),columns=['feature', 'subject', 'ch_name', 'peak', 'prominence', 'peak_type'])
            
            if len(allpeaks) == 0:
                allpeaks = tmpdf.copy()
            else:
                allpeaks = pd.concat([allpeaks, tmpdf])
                                
allpeaks.reset_index(inplace=True)
allpeaks['peak'] = pd.to_numeric(allpeaks['peak'])
allpeaks['prominence'] = pd.to_numeric(allpeaks['prominence'])
allpeaks.drop(columns='index',inplace=True)
            
# for each feature, mark the peaks with 30% highest prominence
allpeaks['count'] = np.zeros(len(allpeaks)).astype(bool)

for feature in allpeaks['feature'].unique():
    
    featdf = allpeaks.loc[allpeaks['feature'] == feature]
    cutoff = np.quantile(featdf['prominence'].values, 0.7)
    allpeaks.loc[allpeaks['feature'] == feature, 'count'] = featdf['prominence'] >= cutoff

# let's create a distance matrix of all electrodes on fsaverage per feature
# FIRST, we create a matrix of time,vertices for all locations
locations = electrode_df[['x', 'y', 'z']]

# different adjacency matrix
dists = scipy.spatial.distance.pdist(locations, metric='euclidean')
dist_matrix = scipy.spatial.distance.squareform(dists)

# create the adjacency matrix based on a distance threshold
threshold = np.quantile(dists, 0.1)
adj_matrix = (dist_matrix < threshold).astype(int)

feature_masks = {}

# this is where we plot the peaks
for ft in reversed(feats): 
    # now we can loop over the TRFs
    # first, we create the reversed mapping of the feature trfs
    # so we only have to do this once
        
    vert_trfs = {}
    for (subject, ch_name, vert, _) in feature_trfs_id[ft]:
        vert_trfs[vert] = (subject, ch_name)
        
    cluster_mask = np.ones((len(times),len(electrode_df))) * np.nan
    trf_array = np.zeros((len(times), len(electrode_df)))
    peakmatrix = np.zeros((len(times), len(electrode_df))) * np.nan
    
    for ix in range(len(feature_trfs[ft])):
        subj, ch_name, vert, tmp_trf = feature_trfs_id[ft][ix]
        
        sublocs = electrode_df.loc[(electrode_df['ch_name'] == ch_name)&(electrode_df['subject'] == subj)]
            
        # find the vertex index
        vert_idx = electrode_df.loc[(electrode_df['subject'] == subj)&(electrode_df['ch_name'] == ch_name)].index[0]
        
        # add the TRF to the trf_array
        trf_array[:,vert_idx] = tmp_trf.data
        
        # find the adjacent channels
        adjacent_array = adj_matrix[vert_idx,:]
        adjacent_electrodes = electrode_df.iloc[np.where(adjacent_array)[0]]
        
        for peaktype in ['peak', 'trough']:
             
            # get the peaks 
            if not prominence:
                pks = allpeaks.loc[(allpeaks['feature'] == ft)&(allpeaks['subject']==subj)&\
                                   (allpeaks['ch_name']==ch_name)&(allpeaks['peak_type']==peaktype), 'peak'].values
                
            else:
                pks = allpeaks.loc[(allpeaks['feature'] == ft)&(allpeaks['subject']==subj)&\
                                   (allpeaks['ch_name']==ch_name)&(allpeaks['peak_type']==peaktype)\
                                       &(allpeaks['count']==True), 'peak'].values
                        
            for pk in pks:
                
                # we assign 1 to all the peak latencies in the peak matrix
                peakmatrix[pk,vert_idx] = 1 
                
                start,stop = int(pk-((peak_window-1)/2)), int(pk+((peak_window-1)/2)+1)
                if start < 0:
                    start = 0
                if stop > 140:
                    stop = 140
                pk_window = list(range(start,stop))
                
                peaking_verts = []
                
                for adj_vert in adjacent_electrodes.iterrows():
                    adj_subj = adj_vert[1]['subject']
                    adj_ch_name = adj_vert[1]['ch_name']
                    
                    # see if adjacent channels have a peak within the peak time window set above
                    if not prominence:
                        adj_pks = allpeaks.loc[(allpeaks['feature'] == ft)&\
                                               (allpeaks['subject']==adj_subj)&\
                                                (allpeaks['ch_name']==adj_ch_name)&\
                                                (allpeaks['peak_type']==peaktype), 'peak'].values
                        
                    else:
                        adj_pks = allpeaks.loc[(allpeaks['feature'] == ft)&\
                                               (allpeaks['subject']==adj_subj)&\
                                                (allpeaks['ch_name']==adj_ch_name)&\
                                                (allpeaks['peak_type']==peaktype)&\
                                                (allpeaks['count']==True), 'peak'].values
                            
                    if len(adj_pks) == 0:
                        # this sensor was not significant for this feature
                        continue
                    
                    if any([p in pk_window for p in adj_pks]):
                        peaking_verts.append(adj_vert)
                            
                # mask is 1 for the time-window if the number of peaking verts
                if len(peaking_verts) >= number_of_verts:
                    
                    cluster_mask[np.array(pk_window), vert_idx] = 1
                    
                    for pv in peaking_verts:
                        
                        pv_ix = pv[0]
                        cluster_mask[np.array(pk_window),pv_ix] = 1
             
    feature_masks[ft] = cluster_mask
    
    fig,ax=plt.subplots(nrows=2, figsize=(18,10), gridspec_kw={'height_ratios':[0.4,1]})
    
    ax[1].set_xmargin(0)
            
    for vert_i, vert in enumerate(electrode_df['vert']):
        
        data = trf_array[:, vert_i].copy()
        mask = cluster_mask[:, vert_i].copy()
        
        if np.std(data) == 0.0 and np.sum(data) == 0:
            
            # check if mask is also zero!
            if sum(np.nan_to_num(mask)) != 0.0:
                print('indexing issue identified')
            
            # empty vertex
            continue
        
        else:
            plot_mask = data * mask       
            ax[1].plot(times, data, lw=2, alpha=0.3, color=electrode_df.iloc[vert_i][['r', 'g', 'b']])
            ax[1].plot(times, plot_mask, lw=6, alpha=0.8, color=electrode_df.iloc[vert_i][['r', 'g', 'b']])
        
    zero_mask = np.nan_to_num(cluster_mask)
    
    # we mask the TRFs using the peaks, averaged over electrodes
    masked_data_mean = np.mean(abs(trf_array * zero_mask), 1)
    
    # and then extract peaks from this
    highest = np.array(scipy.signal.find_peaks(masked_data_mean, distance=int(peak_space_s*128))[0],dtype=int)
    
    if len(highest) > 6:
        
        highest_prom = scipy.signal.peak_prominences(masked_data_mean, highest)[0]
        highest = sorted(highest[np.argsort(-highest_prom)[:6]])
    
    # divide the upper axis for easy location
    ax_divider = make_axes_locatable(ax[0])
   
    for hindex,sample in enumerate(highest):      
        
        # create a brain
        brain = mne.viz.Brain(
            'fsaverage',
            "lh",
            "inflated",
            subjects_dir=subjects_dir,
            cortex='gainsboro',
            alpha=1,
            background="white",
            views=['lateral'],
            size=(1600, 1600),
            title=ft,
            silhouette=True)

        brain.add_annotation('aparc', borders=True, color='white')
        
        ax[1].axvline(times[sample], alpha=0.5, lw=2, color='grey', zorder=0, ls=':')
        
        # add an axis for each peak
        if hindex == 0:
            cax = ax[0]
        else:
            cax = ax_divider.append_axes("right", size='100%') #, size='10%', pad=0.1)
        
        # get the coefficients for each sensor and plot it onto the brain
        plotted_verts = []
        for vert_i2, vert2 in enumerate(electrode_df['vert']):
            
            data = trf_array[:, vert_i2].copy()
            mask = cluster_mask[:, vert_i2].copy()
            
            if np.std(data) == 0.0 and np.sum(data) == 0:
                
                # check if mask is also zero. if it is, indexing has gone wrong
                if sum(np.nan_to_num(mask)) != 0.0:
                    print('indexing issue identified')
                
                # empty vertex
                continue
            
            coef = data[sample]

            if mask[sample] == 1:
                scale_factor = 0.9
            else:
                scale_factor = 0.5
            
            # here: specify color - use the colordict defined above
            focus_color = coef_colordict[coef]
            
            vert_for_plot = check_plotted_verts(vert2, plotted_verts)
            plotted_verts.append(vert_for_plot)
            
            # add the vert to the image
            brain.add_foci(vert2, hemi='lh',
                           color=focus_color,
                           alpha=1,
                           scale_factor=scale_factor,
                           coords_as_verts=True)
        
        img = brain.screenshot()
        cax.imshow(img)
        cax.set_title(f'{np.round(times[sample],3)}s', fontsize='medium')
        cax.set_axis_off()
        
        brain.close()
            
    # now we draw lines from the vertical line to the brain plots
    transFigure = fig.transFigure.inverted()
    
    for hindex,sample in enumerate(highest):
        
        # now we draw a line from the vertical line to the brain
        xline = times[sample]
        yline = ax[1].get_ylim()[1]
                
        xbrain = (1600/len(highest) * hindex) + 899.5/len(highest) #(1/len(highest))*(hindex+1)
        ybrain = 1550
        
        linecoord = transFigure.transform(ax[1].transData.transform([xline,yline]))
        braincoord = transFigure.transform(ax[0].transData.transform([xbrain,ybrain]))

        line = Line2D((linecoord[0],braincoord[0]),(linecoord[1],braincoord[1]),
                                       transform=fig.transFigure, linewidth=2, linestyle='dotted',
                                       color='grey', alpha=0.5)
        fig.lines.append(line)
        
    ax[1].set_xlabel('time (s)')
    ax[1].set_ylabel('coef. (a.u.)')
    
    for spine in ['bottom','left']:
        ax[1].spines[spine].set_linewidth(2)
    
    ax[1].tick_params(width=2,axis='both')
    plt.suptitle(ft, fontsize='x-large')
    
    sns.despine()         
    
    fig.savefig(f'{FIG_PATH}/{band}-{ft}-TRF-win{peak_window_time*1000}-nverts{number_of_verts}-smooth{smooth}-prom{prominence}.svg')
    
    # plot the modulation spectrum of this (smoothed) data
    modfig, modax =  plt.subplots(figsize=(10,10))
    
    for vert_i, vert in enumerate(electrode_df['vert']):
        
        data = trf_array[:, vert_i].copy()
        mask = cluster_mask[:, vert_i].copy()
        
        if np.std(data) == 0.0 and np.sum(data) == 0:
            
            # check if mask is also zero!
            if sum(np.nan_to_num(mask)) != 0.0:
                print('indexing issue identified')
            
            # empty vertex
            continue
        
        else:
            color = electrode_df.iloc[vert_i][['r', 'g', 'b']]
            
            if sum(np.isnan(mask)) == len(mask):
                continue
            else:
                 modax.psd(data, NFFT=128, Fs=128, 
                        color=color, alpha=0.7, lw=2)

    modax.set_title(ft)
    modfig.savefig(f'{FIG_PATH}/{band}-{ft}-TRF-win{peak_window_time*1000}-nverts{number_of_verts}-smooth{smooth}-prom{prominence}-MODULATION.svg')
   
    # now I am plotting super small colorbar and a little brain with the sensors for each feature
    # separately because of the lines pointing at the brains
    extra_fig, extra_ax = plt.subplots(nrows=2, figsize=(3,10), gridspec_kw={'height_ratios':[0.4,1]})
    
    # plot a brain on extra_ax[1]
    brain = mne.viz.Brain(
        'fsaverage',
        "lh",
        "inflated",
        subjects_dir=subjects_dir,
        cortex='gainsboro',
        alpha=1,
        background="white",
        views=['lateral', 'medial'],
        size=(1600, 3200),
        title=ft,
        silhouette=True)

    brain.add_annotation('aparc', borders=True, color='white')
    
    # loop over the vertices of significant sensors
    for ix in range(len(feature_trfs[ft])):
        subj, ch_name, vert, tmp_trf = feature_trfs_id[ft][ix]
        
        sublocs = electrode_df.loc[(electrode_df['ch_name'] == ch_name)&(electrode_df['subject'] == subj)]
            
        # find the vertex index
        vert = electrode_df.loc[(electrode_df['subject'] == subj)&(electrode_df['ch_name'] == ch_name), 'vert'].values[0]
        
        # take the color from the dataframe
        color = electrode_df.loc[(electrode_df['subject'] == subj)&(electrode_df['ch_name'] == ch_name)][['r', 'g', 'b']].values
        
        # add the vert to the image
        brain.add_foci(vert, hemi='lh',
                       color=color,
                       alpha=1,
                       scale_factor=0.6,
                       coords_as_verts=True)
        
    # make sure we see ventrotemporal cortex
    brain.show_view(row=1,elevation=130) 
    img = brain.screenshot()
    extra_ax[1].imshow(img)
    extra_ax[1].set_axis_off()
    brain.close()
        
    # plot a colormap using the scalarmappable
    cbar = plt.colorbar(sm, cax=extra_ax[0],shrink=0.5, label='coef. (a.u.)')
    cbar.ax.tick_params(labelsize='small')
    cbar.ax.set_ylabel(ylabel='coef. (a.u.)', fontdict={'size':'medium'})
    ax_divider = make_axes_locatable(extra_ax[0])
    
    # add extra axes and remove their visibility to make sure the
    # colorbar is not extremely wide
    cax = ax_divider.append_axes("right", size='700%')
    cax.set_axis_off()
    
    # save this feature
    extra_fig.savefig(f'{FIG_PATH}/{band}-{ft}-TRF-win{peak_window_time*1000}-nverts{number_of_verts}-smooth{smooth}-prom{prominence}-CBAR.svg')
