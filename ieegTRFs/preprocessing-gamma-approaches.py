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
import scipy

# iMEEG / MRI / BIDS
import mne
import openneuro
from mne_bids import (
    BIDSPath,
    find_matching_paths,
    get_entity_vals,
    read_raw_bids,
)

from ieegTRFs.config import *

# %% Downloading the data
# # DO NOT UNCOMMENT unless you want to download the data:
#openneuro.download(dataset='ds003688', target_dir=DATA_PATH, 
 #                  include=os.listdir(DATA_PATH)[1:]) 
 
# %% Create a subfolder to store the preprocessed data
savedir = f'{DATA_PATH}/derivatives/preprocessed'

if not os.path.isdir(savedir):
    os.mkdir(savedir)

# %% BIDS settings
task = 'film' # not interested in resting state
suffix = 'ieeg' # only the ieeg data, not fmri
datatype = "ieeg"
extensions = [".eeg", ".vhdr", ".vmrk"]  # ignore .json files

# %% Filter in delta, theta, and extract gamma power using morlet
for subject in SUBJECTS:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-gamma-filtering-log.txt'):
        print('subject exists, moving on')
        # participant exists, no need
        continue
    
    with open(f'{LOG_PATH}/{subject}-gamma-filtering-log.txt', "w") as logfile:
    
        if subject == 'sub-09':
            run = '2'
            logfile.write('subject not analyzed')
            continue # this participant is problematic
        elif subject in ['sub-54', 'sub-57']:
            run = '2'
        else:
            run = '1'
            
        logfile.write(f'Subject {subject} is a new subject, younger than 18 years and/or left handed')
            
        # first we check if the acq_time is valid - sometimes it is set to 1900 
        # or even 1894 and the program doesn't run
        scans = pd.read_csv(f'{DATA_PATH}/{subject}/ses-iemu/{subject}_ses-iemu_scans.tsv', sep='\t')
        for i,scan_type in scans.iterrows():
            if not scan_type['acq_time'].startswith('20'):
                logfile.write(f'Previous acq_time: {scan_type["acq_time"]}\n')
                scan_type['acq_time'] = "".join(['2019', scan_type['acq_time'][4:]])
                logfile.write(f'New acq_time: {"".join(["2019", scan_type["acq_time"][4:]])}\n')
                
                # store this to make the files accessible later
                scans.to_csv(f'{DATA_PATH}/{subject}/ses-iemu/{subject}_ses-iemu_scans.tsv', sep='\t')
        
            else:
                # it has already been corrected
                print(scan_type['acq_time'])
                continue
            
        # % BIDS settings 
        bids_path = BIDSPath(root=DATA_PATH, session='iemu', task=task, suffix=suffix,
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
                                    root=DATA_PATH)
        channels = pd.read_csv(str(channels_path.match()[0]), sep='\t', header=0, index_col=None)
        
        # % load the data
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
        
        # % Remove line frequency interference
        raw.notch_filter(freqs=np.arange(50, 251, 50))
        logfile.write('Applied notch filter\n')
                      
        # rereference
        raw, _ = mne.set_eeg_reference(raw.copy(), 'average')
        logfile.write('Rereferenced to average\n')
        
        # set_montage
        # the coordinate frame of the montage
        montage = raw.get_montage()
        raw.set_montage(montage)
        
        # epoch and obtain high gamma power
        # Define frequencies for high-gamma range (70-150 Hz)
        if raw.info['sfreq'] < 512:
            logfile.write(f"Sampling rate currently incompatible ({raw.info['sfreq']})\n")
            continue
    
        else:
            if raw.info['sfreq'] > 512:
                logfile.write(f"Resampling from {raw.info['sfreq']} to 512 Hz...\n")
                raw = raw.resample(sfreq=512)
            
            # # # # # # Nelson gamma # # # # #
            # get events
            events, event_id = mne.events_from_annotations(raw)
            
            # finally: get gamma with morlet
            freqs = np.linspace(70, 150, num=40)  # 40 frequencies from 70 to 150 Hz
                        
            # % epoch the data to remove the music parts
            epochs = mne.Epochs(raw, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            logfile.write('computed epochs\n')
            
            speech_epochs = epochs[np.str_('speech')] # 6 epochs
            del epochs
            
            # time-frequency decomposition using Morlet wavelets
            power = mne.time_frequency.tfr_morlet(
                speech_epochs, freqs=freqs, n_cycles=5, use_fft=True,
                return_itc=False, decim=4, average=False)
            
            # aerage across frequencies (broadband HGP)
            hgp = power.data.mean(axis=2)  # shape: (n_epochs, n_channels, n_times)
            
            # convert to decibel scale relative to entire experiment mean
            baseline_mean = hgp.mean(axis=(0, 2), keepdims=True)  # mean over all time & trials
            hgp_db = 10 * np.log10(hgp / baseline_mean)
            
            power_db = mne.EpochsArray(hgp_db, power.info)
            logfile.write('computed gamma power, saving...\n')
            
            with open(f'{savedir}/{subject}-nelson-gamma-epochs.pkl', 'wb') as f:
                pickle.dump(power_db, f)
                
            logfile.write(f'saved Nelson gamma power to {subject}-nelson-gamma-epochs.pkl\n')
            
            # # # # # # Hilbert gamma # # # # #
            # band-pass filter as before
            raw_hgp = raw.copy().filter(70, 150)
            hgp_epochs = mne.Epochs(raw_hgp, events=None, tmin=0, tmax=31, preload=True, baseline=None, event_repeated='merge')
            hgp_epochs = hgp_epochs[np.str_('speech')]
            
            # extract data
            dt = hgp_epochs.get_data()
            power = np.abs(scipy.signal.hilbert(dt, axis=-1))
            mean_power = np.mean(power, axis=(0,2), keepdims=True)
            power_hb = 10 * np.log10(power / mean_power)
            
            # turn back into an Epochs array
            power_hb = mne.EpochsArray(power_hb, hgp_epochs.info)
            
            # resample
            power_hb = power_hb.resample(sfreq=128)
            
            with open(f'{savedir}/{subject}-hilbert-gamma-epochs.pkl', 'wb') as f:
                pickle.dump(power_hb, f)
            
            logfile.write('finished!')            
