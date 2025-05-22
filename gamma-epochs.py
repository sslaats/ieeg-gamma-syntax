# -*- coding: utf-8 -*-
"""
Created on Mon Dec 16 11:17:22 2024

@author: slaats
"""
# %% load packages
import os
import numpy as np
import pandas as pd
import pickle
from scipy.stats import mode
import scipy
from sklearn.preprocessing import minmax_scale
import matplotlib.pyplot as plt


# iMEEG / MRI
import mne
from mne.datasets import fetch_fsaverage
from mne.viz import plot_alignment, snapshot_brain_montage
from mne.datasets import sample
from mne.time_frequency import EpochsTFR
from mne.preprocessing import ICA
import nibabel as nib

# local modules
from utils import lag_span, lag_matrix
from ieeg import TRF

# BIDS
import openneuro
from mne_bids import (
    BIDSPath,
    find_matching_paths,
    get_entity_vals,
    make_report,
    print_dir_tree,
    read_raw_bids,
    get_head_mri_trans,
    get_anat_landmarks
)

# %% suitable participants
participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 16
#hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                           
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')] #  (participants['handedness']==hand) &

# %% find their structural MRIs and write all of this to a file
with open('C:/Users/slaats/Documents/data/ds003688/pplist-expanded.txt', 'w') as f:
    for pp in suitable.iterrows():
        ppid = pp[1]["participant_id"]
        mri = f'/srv/beegfs/scratch/users/s/slaats/ds003688/{ppid}/ses-mri3t/anat/{ppid}-01_ses-mri3t_run1_T1w.nii.gz'        
        f.write(f'{ppid}\t{mri}\n')  

# %% difference
with open('C:/Users/slaats/Documents/data/ds003688/pplist-diff.txt', 'w') as f:
    for pp in suitable.iterrows():
        if pp[1]['age'] < 18 or pp[1]['handedness'] == 'L':
            # new pp, write this one
            ppid = pp[1]["participant_id"]
            mri = f'/srv/beegfs/scratch/users/s/slaats/ds003688/{ppid}/ses-mri3t/anat/{ppid}-01_ses-mri3t_run1_T1w.nii.gz'        
            f.write(f'{ppid}\t{mri}\n')
        else:
            print('we have this one already, continuing')
            continue
    

# %% download the data, bids settings
dataset = 'ds003688'
bids_root = 'C:/Users/slaats/Documents/data/ds003688'
# DO NOT UNCOMMENT unless you want to download the data:
#openneuro.download(dataset=dataset, target_dir=bids_root, include=os.listdir(bids_root)[1:]) 
#print_dir_tree(bids_root, max_depth=6)

task = 'film' # not interested in resting state
suffix = 'ieeg' # only the ieeg data, not fmri
sessions = get_entity_vals(bids_root, "session")
datatype = "ieeg"
extensions = [".eeg", ".vhdr", ".vmrk"]  # ignore .json files

bids_paths = find_matching_paths(bids_root, datatypes=datatype, 
                                 sessions=sessions, extensions=extensions)

# %% calculate delta phase and gamma power
savedir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/preprocessed'
for subject in suitable['participant_id'].values:
    
    if os.path.isfile(f'{savedir}/{subject}-filtering-log.txt'):
        print('subject exists, moving on')
        # participant exists, no need
        continue
    
    with open(f'{savedir}/{subject}-filtering-log.txt', "w") as logfile:
    
        if subject == 'sub-09':
            run = '2'
            logfile.write('subject not analyzed')
            continue # skip for now, too much wrong with this pp
        elif subject in ['sub-54', 'sub-57']:
            run = '2'
        else:
            run = '1'
            
        logfile.write(f'Subject {subject} is a new subject, younger than 18 years and/or left handed')
            
        # first we check if the acq_time is valid - sometimes it is set to 1900 
        # or even 1894 and the program doesn't run
        scans = pd.read_csv(f'{bids_root}/{subject}/ses-iemu/{subject}_ses-iemu_scans.tsv', sep='\t')
        for i,scan_type in scans.iterrows():
            if not scan_type['acq_time'].startswith('20'):
                logfile.write(f'Previous acq_time: {scan_type["acq_time"]}\n')
                scan_type['acq_time'] = "".join(['2019', scan_type['acq_time'][4:]])
                logfile.write(f'New acq_time: {"".join(["2019", scan_type["acq_time"][4:]])}\n')
                
                # store this to make the files accessible later
                scans.to_csv(f'{bids_root}/{subject}/ses-iemu/{subject}_ses-iemu_scans.tsv', sep='\t')
        
            else:
                # it has already been corrected
                print(scan_type['acq_time'])
                continue
            
        # % BIDS settings 
        bids_path = BIDSPath(root=bids_root, session='iemu', task=task, suffix=suffix,
                             acquisition='clinical', run=run,
                             datatype=datatype, extension=extensions[1])
        bids_path = bids_path.update(subject=subject[-2:])
        
        # get channels
        channels_path = BIDSPath(subject=subject[-2:],
                                    session='iemu',
                                    suffix='channels',
                                    extension='tsv',
                                    datatype=datatype,
                                    task=task,
                                    acquisition='clinical',
                                    root=bids_root)
        channels = pd.read_csv(str(channels_path.match()[0]), sep='\t', header=0, index_col=None)
        
        
        # % try to load the data
        raw = read_raw_bids(bids_path=bids_path, verbose=False)
        raw.set_channel_types({ch_name: str(x).lower()
                if str(x).lower() in ['ecog', 'seeg', 'eeg'] else 'misc'
                                for ch_name, x in zip(raw.ch_names, channels['type'].values)})
        raw.drop_channels([raw.ch_names[i] for i, j in enumerate(raw.get_channel_types()) if j == 'misc'])
        
        # % pick ECoG channels
        raw.pick(picks=['ecog'])
        
        # drop bad channels
        bad_channels = channels['name'][(channels['type'].isin(['ECOG', 'SEEG'])) & (channels['status'] == 'bad')].tolist()
        raw.info['bads'].extend([ch for ch in bad_channels])
        
        logfile.write(f"Dropping bad channels: {raw.info['bads']}\n")
        raw.drop_channels(raw.info['bads'])
        
        # Load the data
        raw.load_data()
        logfile.write('Loaded the data\n')
        
        # % Then we remove line frequency interference
        raw.notch_filter(freqs=np.arange(50, 251, 50))
        logfile.write('Applied notch filter\n')
                      
        # ica
        ica = ICA(n_components=15, max_iter='auto', random_state=97)
        ica.fit(raw)
        ica
        
        # rereference
        raw, _ = mne.set_eeg_reference(raw.copy(), 'average')
        logfile.write('Rereferenced to average\n')
        
        # set_montage
        # the coordinate frame of the montage
        montage = raw.get_montage()
       # trans = mne.coreg.estimate_head_mri_t(subject, bids_root)
       
        #montage.add_mni_fiducials(bids_root)
    
        print(montage.get_positions()["coord_frame"])
        
        raw.set_montage(montage)
        
        # add fiducials to montage
       
        # epoch and obtain high gamma power
        # Define frequencies for high-gamma range (70-150 Hz)
        if raw.info['sfreq'] < 512:
            logfile.write(f"Sampling rate currently incompatible ({raw.info['sfreq']})\n")
            continue
    
        else:
            if raw.info['sfreq'] > 512:
                logfile.write(f"Resampling from {raw.info['sfreq']} to 512 Hz...\n")
                raw = raw.resample(sfreq=512)
            
            # get events
            events, event_id = mne.events_from_annotations(raw)
            
            # get gamma with hilbert
            gamma_hilbert = raw.copy().filter(70,120).apply_hilbert(envelope=True) #.get_data().T
            logfile.write('computed gamma power with hilbert, epoching...\n')
            
            gamma_epochs = mne.Epochs(gamma_hilbert, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            logfile.write('computed gamma epochs\n')
            
            # get the speech epochs
            gamma_speech_epochs = gamma_epochs[np.str_('speech')]
            gamma_speech_epochs = gamma_speech_epochs.resample(sfreq=128)
            del gamma_epochs
            
            with open(f'{savedir}/{subject}-hilbert-gamma-epochs.pkl', 'wb') as f:
                pickle.dump(gamma_speech_epochs, f)
                
            logfile.write(f'saved gamma power to {subject}-hilbert-gamma-epochs.pkl\n')
            
            # get theta
            theta = raw.copy().filter(4.0, 8.0)
            logfile.write('filtered into theta, epoching...\n')
            
            theta_epochs = mne.Epochs(theta, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            logfile.write('computed theta epochs\n')
            
            # get the speech epochs
            theta_speech_epochs = theta_epochs[np.str_('speech')]
            theta_speech_epochs = theta_speech_epochs.resample(sfreq=128)
            del theta_epochs
            
            with open(f'{savedir}/{subject}-theta-epochs.pkl', 'wb') as f:
                pickle.dump(theta_speech_epochs, f)
                
            logfile.write(f'saved theta activity to {subject}-theta-epochs.pkl\n')
            
            # get delta 
            delta = raw.copy().filter(0.5, 4.0)
            logfile.write('filtered into delta, epoching...\n')
            
            delta_epochs = mne.Epochs(delta, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            logfile.write('computed delta epochs\n')
            
            # get the speech epochs
            delta_speech_epochs = delta_epochs[np.str_('speech')]
            delta_speech_epochs = delta_speech_epochs.resample(sfreq=128)
            del delta_epochs
            
            with open(f'{savedir}/{subject}-delta-epochs.pkl', 'wb') as f:
                pickle.dump(delta_speech_epochs, f)
                
            logfile.write(f'saved delta activity to {subject}-delta-epochs.pkl\n')
            
            
            # finally: get gamma with morlet
            freqs = np.linspace(70, 150, num=40)  # 40 frequencies from 70 to 150 Hz
            
            # Define the number of cycles for the Morlet wavelet (related to wavelet width)
            n_cycles = freqs / 2.  # Typically set to freqs/2 for a trade-off between time and frequency resolution
            
            # % epoch the data to remove the music parts
            epochs = mne.Epochs(raw, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            logfile.write('computed epochs\n')
            
            speech_epochs = epochs[np.str_('speech')] # 6 epochs
            del epochs
                        
            power = mne.Epochs.compute_tfr(speech_epochs, method='morlet', freqs=freqs, n_cycles=n_cycles,
                                           use_fft=True, return_itc=False, decim=4, average=False)
            
            # Convert power to decibels relative to the epoch mean
            baseline_power = np.mean(np.mean(power.data, axis=-1, keepdims=True), axis=0, keepdims=True)  # Mean power over time for each channel
            power_db = 10 * np.log10(power.data / baseline_power)
            
            power_db = np.mean(power_db, axis=2)
            power_db = mne.EpochsArray(power_db, power.info)
            logfile.write('computed gamma power, saving...\n')
            
            with open(f'{savedir}/{subject}-gamma-epochs.pkl', 'wb') as f:
                pickle.dump(power_db, f)
                
            logfile.write(f'saved gamma power to {subject}-gamma-epochs.pkl\n')
            logfile.write('finished!')            
