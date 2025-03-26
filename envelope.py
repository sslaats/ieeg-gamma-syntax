# -*- coding: utf-8 -*-
"""
Created on Wed Nov 20 10:05:02 2024

@author: slaats
"""
import pandas as pd
import numpy as np
import scipy
import ffmpeg
import pydub
import pickle

from utils import signal_envelope

videopath = 'C:/Users/slaats/Documents/data/ds003688/stimuli/pippi_on_the_run_edited4brain_recordings.AVI'

# %% load the video, save the audio to MPR
video = ffmpeg.input(videopath)
out, err = video.output('C:/Users/slaats/Documents/data/ds003688/stimuli/audio.mp3',
                        acodec='mp3').run(capture_stdout=True, capture_stderr=True)

# %% convert to wav
mp3 = pydub.AudioSegment.from_mp3('C:/Users/slaats/Documents/data/ds003688/stimuli/audio.mp3')
wav = mp3.export('C:/Users/slaats/Documents/data/ds003688/stimuli/audio.wav', format='wav')

# %% load wav to numpy
fs, audio = scipy.io.wavfile.read('C:/Users/slaats/Documents/data/ds003688/stimuli/audio.wav')

# %% we only want the speech, not the music - can be done as epochs
onsets = np.linspace(30, 360, 12)[::2]

for number,onset in enumerate(onsets):
    on = int(onset * fs)
    off = int((onset + 31) * fs)
    
    # select the audio bit
    tmp_audio = audio.copy()[on:off,:]
    
    # average the two for mono
    tmp_audio = np.mean(tmp_audio, axis=1)
    
    # scale the audio to save it -needs to be float16 for WebMAUS
    m = np.max(np.abs(tmp_audio))
    tmp_audio16 = (tmp_audio/m).astype(np.float16)
    
    # save also the audio
   # scipy.io.wavfile.write(filename=f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/speech{number}.wav', \
    #                       rate=fs, data=tmp_audio16)
       
    # take the envelope
    env = signal_envelope(tmp_audio, fs, resample=128)
    
    # store the file
    np.save(f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/envelope-{number}.npy', env)
    
    