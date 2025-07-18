# -*- coding: utf-8 -*-
"""
Created on Thu May 22 13:20:37 2025

@author: slaats
"""

import os
import numpy as np
import mne
from scipy.signal import hilbert
import pandas as pd
import pickle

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

# %% BIDS settings
freq_dict = {'delta-phase': (0.5,4.0),
             'theta-phase': (4.0,8.0)}

task = 'film' # not interested in resting state
suffix = 'ieeg' # only the ieeg data, not fmri
datatype = "ieeg"
extensions = [".eeg", ".vhdr", ".vmrk"]  # ignore .json files

# %% Folder for the preprocessed data
savedir = f'{DATA_PATH}/derivatives/preprocessed'

# %% looping over the subjects
for subject in SUBJECTS:
    
    if os.path.isfile(f'{LOG_PATH}/{subject}-filtering-phase-log.txt'):
        print('subject exists, moving on')
        # participant exists, no need
        continue
    
    with open(f'{LOG_PATH}/{subject}-filtering-phase-log.txt', "w") as logfile:
    
        if subject == 'sub-09':
            run = '2'
            logfile.write('subject not analyzed')
          #  continue # this participant is problematic
        elif subject in ['sub-54', 'sub-57']:
            run = '2'
        else:
            run = '1'
            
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
                #continue
            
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
           # continue
    
        else:
            if raw.info['sfreq'] > 512:
                logfile.write(f"Resampling from {raw.info['sfreq']} to 512 Hz...\n")
                raw = raw.resample(sfreq=512)
            
            # get events
            events, event_id = mne.events_from_annotations(raw)

            for band in ['delta-phase', 'theta-phase']:
                
                logfile.write(f'Band passing to get {band}\n')
                
                lfreq,hfreq = freq_dict[band]
                
                # get band pass 
                bandpassed = raw.copy().filter(lfreq, hfreq, fir_design='firwin')
                
                logfile.write('Extracting phase...\n')
                
                # hilbert transform to obtain phase
                analytic_signal = hilbert(bandpassed._data, axis=1)
                phase = np.angle(analytic_signal) # n_channels, n_times

                # turn phase into a Raw object
                info = raw.info.copy()
                info['description'] = band

                phase_raw = mne.io.RawArray(phase, info)

                # epoch the raw
                logfile.write('Phase extracted! Epoching...\n')
                phase_epochs = mne.Epochs(phase_raw, events=events, tmin=0, tmax=31, 
                                          preload=True, baseline=None,event_repeated='merge')

                # extract speech using trigger 10003
                speech_phase_epochs = phase_epochs[np.str_('10003')]
                
                # resample
                speech_phase_epochs = speech_phase_epochs.resample(sfreq=128)
                
                with open(f'{savedir}/{subject}-{band}-epochs.pkl', 'wb') as f:
                    pickle.dump(speech_phase_epochs, f)
                    
                logfile.write(f'Saved {band} to {subject}-{band}-epochs.pkl\n')


