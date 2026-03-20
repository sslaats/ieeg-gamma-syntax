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

from ieegTRFs.utils import signal_envelope
from ieegTRFs.config import *

from wordfreq import zipf_frequency as zipf
from minicons import scorer
import scipy.stats as stats

import matplotlib.pyplot as plt
import seaborn as sns

# %% PART 1 - ENVELOPE 
#########################################################################################
# The video was acquired via the authors of the dataset
# not shared here, the envelopes are in the 'stimuli' folder
videopath = f'{DATA_PATH}/stimuli/pippi_on_the_run_edited4brain_recordings.AVI'

# load the video, save the audio to MPR
video = ffmpeg.input(videopath)
out, err = video.output(f'{STIM_PATH}/audio.mp3',
                        acodec='mp3').run(capture_stdout=True, capture_stderr=True)

# convert to wav
mp3 = pydub.AudioSegment.from_mp3(f'{STIM_PATH}/audio.mp3')
wav = mp3.export(f'{STIM_PATH}/audio.wav', format='wav')

# load wav to numpy
fs, audio = scipy.io.wavfile.read(f'{STIM_PATH}/audio.wav')

# we only want the speech, not the music - can be done as epochs
onsets = np.linspace(30, 360, 12)[::2]

for number,onset in enumerate(onsets):
    on = int(onset * fs)
    off = int((onset + 31) * fs)
    
    # select the audio bit
    tmp_audio = audio.copy()[on:off,:]
    
    # average the two for mono
    tmp_audio = np.mean(tmp_audio, axis=1)
    
    # scale the audio to save it -needs to be float16 for WebMAUS
    #m = np.max(np.abs(tmp_audio))
    #tmp_audio16 = (tmp_audio/m).astype(np.float16)
    
    # save also the audio
    #scipy.io.wavfile.write(filename=f'{STIM_PATH}/speech{number}.wav', \
     #                      rate=fs, data=tmp_audio16)
       
    # take the envelope
    env = signal_envelope(tmp_audio, fs, resample=128)
    
    # store the file
    np.save(f'{STIM_PATH}/envelope-{number}.npy', env)
    
# %% PART 2 - word features
# load the word onsets
word_onsets = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/sound_annotation_words_edit.tsv', sep='\t')

# add epoch counter & word frequency
epochcounter = []
wfcounter = []

for i,row in word_onsets.iterrows():
    if float(row['onset']) > 330:
        epochcounter.append(5)
    elif float(row['onset']) > 270:
        epochcounter.append(4)
    elif float(row['onset']) > 210:
        epochcounter.append(3)
    elif float(row['onset']) > 150:
        epochcounter.append(2)
    elif float(row['onset']) > 90:
        epochcounter.append(1)    
    elif float(row['onset']) > 30:
        epochcounter.append(0)
        
    # get the word frequency values
    wfcounter.append(zipf(row['item'], 'nl'))
        
word_onsets['epoch'] = epochcounter
word_onsets['wf'] = wfcounter
word_onsets['epochtime'] = word_onsets['onset'] - ((1 + word_onsets['epoch'])*30 + word_onsets['epoch']*30)

# load the model (GPT2 small Dutch by GroNLP)
model = scorer.IncrementalLMScorer('GroNLP/gpt2-small-dutch', 'cpu')

# we score per epoch
dfs = []

# we score per epoch
for epoch in word_onsets['epoch'].unique():
   
    tmp = word_onsets.loc[word_onsets['epoch']==epoch]
     
    context = ' '.join(tmp['item'].values)
    surprisal = model.word_score(context, surprisal=True, base_two=True)[0]
    
    # extract the values
    surprisal_values = [wrd_surprisal[1] for wrd_surprisal in surprisal]
    
    # we set the first value of entropy to 0.0 (no context)
    entropy_values = [0.0]
    
    # for entropy we will need to loop
    contexts = [' '.join(tmp.iloc[0:row_index]['item'].values) for row_index,(_,_) in enumerate(tmp.iterrows())]
    logprobs = model.next_word_distribution(contexts[1:])
    
    # convert the logits to probabilities & convert to entropy
    for wrd_logprob in logprobs:
        entropy_values.append(stats.entropy(np.exp(wrd_logprob),base=2))
           
    tmp = tmp.assign(surprisal = np.asarray(surprisal_values), entropy = np.asarray(entropy_values))
    dfs.append(tmp)
    
word_onsets = pd.concat(dfs)
#word_onsets = word_onsets.drop('Unnamed: 0', axis=1) # remove unnecessary axis

# save it
word_onsets.to_csv(f'{STIM_PATH}/lexicalfeatures.csv')

# %% we turn these into time courses - not z-scored
features = ["envelope","onset","wf","wordorder", "surprisal","entropy","bottomup","topdown", "leftcorner"]
lexical = {ft: [] for ft in features}
lexical['epoch'] = []

lexfeat = pd.read_csv(f'{STIM_PATH}/lexicalfeatures.csv')
syntfeat = pd.read_csv(f'{STIM_PATH}/syntacticfeatures.csv')

# %%
syntfeat['wordorder']=np.hstack([np.array(range(1,len(syntfeat.loc[syntfeat['sentence_id']==sent_id])+1)) for sent_id in syntfeat['sentence_id'].unique()])

lexfeat[['wordorder', 'bottomup', 'topdown', 'leftcorner']] = syntfeat[['wordorder', 'bottomup', 'topdown', 'leftcorner']]
del syntfeat

win = scipy.signal.windows.gaussian(128, std=0.015*128)

for epoch_idx in lexfeat['epoch'].unique():
    
    feats = lexfeat.loc[lexfeat['epoch'] == epoch_idx]

    # read speech envelope
    # from file - for later
    env = np.load(f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/envelope-{epoch_idx}.npy')
    
    # zscore the envelope
    # env = scipy.stats.zscore(env)
    N = len(env)
    lexical['epoch'].append(np.array([epoch_idx]*N))
    lexical['envelope'].append(env)
             
    # temporary zeros predictor
    tmp_wo = np.zeros((N))
    
    word_onset_as_index = np.array(np.round(feats['epochtime'].values * 128), dtype=int)
    
    if 'onset' in features:
        tmp_wo[word_onset_as_index] = 1
        lexical['onset'].append(np.apply_along_axis(np.convolve, 0, tmp_wo, win, 'same'))
            
    for ft in features:
        if ft in ['envelope', 'onset']:
            continue
        
        vals = feats[ft].values
        #vals = scipy.stats.zscore(feats[ft].values)
                        
        tmp_ft = np.zeros((N))
        tmp_ft[word_onset_as_index] = vals
        
        lexical[ft].append(np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same'))
        
# %% add this to a dataframe
lexical = {ft: np.concatenate(lexical[ft]) for ft in lexical.keys()}
lexical_df = pd.DataFrame.from_dict(lexical)
lexical_df.to_csv(f'{STIM_PATH}/feature_timecourses.csv')

# %% we plot all the features
fig,axes = plt.subplots(nrows=len(features), figsize=(9,9), sharex=True, sharey=True)
for ft,ax in zip(features, axes):
    
    # zscore the feature
    ftvals = lexical_df[ft].values
    z = stats.zscore(ftvals)
    
    ax.plot(z)
    
    ax.set_title(ft)
sns.despine()
plt.tight_layout()

fig.savefig(f'{FIG_PATH}/features_zscored_wordorder.svg')

# %% z-score the features and save
lexical_df.update(lexical_df[features].apply(stats.zscore))
lexical_df.to_csv(f'{STIM_PATH}/feature_timecourses_zscored.csv')

# %% create split features

# load the features
lexfeat = pd.read_csv(f'{STIM_PATH}/lexicalfeatures.csv')
syntfeat = pd.read_csv(f'{STIM_PATH}/syntacticfeatures.csv')
lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]
del syntfeat

# collect feature names
# for later processing of the spikes
fnames = []

# where is the row
for sfeat in ['bottomup', 'topdown']:

    for feature in ['surprisal', 'entropy']:
        
        # find the median
        median = np.percentile(lexfeat[feature], q=50)
        print(f'{feature} median = {median}')
        
        median_row = lexfeat.loc[ (lexfeat[feature] == median) ].index[0]
        print(f'row = {median_row}')
        
        high_idx = np.where(lexfeat[feature] > median)
        low_idx = np.where(lexfeat[feature] < median)
        
        lexfeat[f'{sfeat}_high_{feature}'] = np.zeros((len(lexfeat)))
        lexfeat.loc[high_idx[0], f'{sfeat}_high_{feature}'] = lexfeat.loc[high_idx[0], sfeat]
        fnames.append(f'{sfeat}_high_{feature}')
        
        lexfeat[f'{sfeat}_low_{feature}'] = np.zeros((len(lexfeat)))
        lexfeat.loc[low_idx[0], f'{sfeat}_low_{feature}'] = lexfeat.loc[low_idx[0], sfeat]
        fnames.append(f'{sfeat}_low_{feature}')
        
    # also generate random indices for comparison
    # do this 1000 times
    presence_matrix = []
    
    for i in range(1000):
    
        ix = list(lexfeat.index.copy())
        mask = np.zeros(len(ix))
        
        # the median is not in the actual splits
        # so we remove it here too
        ix.remove(median_row)
        
        # random choice
        hrnd_idx = np.random.choice(ix, size=int(len(ix)/2), replace=False)
        hrnd_idx.sort()
        
        mask[hrnd_idx] = 1
        presence_matrix.append(mask)
        
        # take the difference between the chosen & full set of indices
        lrnd_idx = np.asarray(list(set(ix).difference(set(hrnd_idx))))
        lrnd_idx.sort()
        
        # add them to the dataframe
        lexfeat[f'{sfeat}_high_random_{i}'] = np.zeros((len(lexfeat)))
        lexfeat.loc[hrnd_idx, f'{sfeat}_high_random_{i}'] = lexfeat.loc[hrnd_idx, sfeat]
        
        lexfeat[f'{sfeat}_low_random_{i}'] = np.zeros((len(lexfeat)))
        lexfeat.loc[lrnd_idx, f'{sfeat}_low_random_{i}'] = lexfeat.loc[lrnd_idx, sfeat]
        fnames.append(f'{sfeat}_high_random_{i}')
        fnames.append(f'{sfeat}_low_random_{i}')
        
# %% visualize the splits 
presence_matrix = np.array(presence_matrix)  # Shape: (1000, 441)

# Visualization
plt.figure(figsize=(12, 6))
plt.imshow(presence_matrix[:100,:], aspect='auto', cmap='gray_r', interpolation='none')
plt.xlabel('Index')
plt.ylabel('Permutation #')
plt.title('Index Inclusion Across 100 Random Splits (White = Selected)')
plt.colorbar(label='Included (1) / Not (0)')
plt.tight_layout()
plt.show()


# %% turn them into time-courses
win = scipy.signal.windows.gaussian(128, std=0.015*128)

# re-state the features
features = ["envelope","onset","wf","surprisal","entropy","bottomup","topdown", "leftcorner"] + fnames
lexical = {ft: [] for ft in features}
lexical['epoch'] = []

for epoch_idx in lexfeat['epoch'].unique():
    
    feats = lexfeat.loc[lexfeat['epoch'] == epoch_idx]

    # read speech envelope
    # from file - for later
    env = np.load(f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/envelope-{epoch_idx}.npy')
    
    # zscore the envelope
    # env = scipy.stats.zscore(env)
    N = len(env)
    lexical['epoch'].append(np.array([epoch_idx]*N))
    lexical['envelope'].append(env)
             
    # temporary zeros predictor
    tmp_wo = np.zeros((N))
    
    word_onset_as_index = np.array(np.round(feats['epochtime'].values * 128), dtype=int)
    
    if 'onset' in features:
        tmp_wo[word_onset_as_index] = 1
        lexical['onset'].append(np.apply_along_axis(np.convolve, 0, tmp_wo, win, 'same'))
            
    for ft in features:
        if ft in ['envelope', 'onset']:
            continue
        
        vals = feats[ft].values
        #vals = scipy.stats.zscore(feats[ft].values)
                        
        tmp_ft = np.zeros((N))
        tmp_ft[word_onset_as_index] = vals
        
        lexical[ft].append(np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same'))
        
# %% add this to a dataframe
lexical = {ft: np.concatenate(lexical[ft]) for ft in lexical.keys()}
lexical_df = pd.DataFrame.from_dict(lexical)
lexical_df.to_csv(f'{STIM_PATH}/feature_timecourses_split.csv')

