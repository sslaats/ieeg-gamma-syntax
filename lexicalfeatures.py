# -*- coding: utf-8 -*-
"""
Created on Fri Oct 18 09:25:07 2024

@author: slaats
"""
import pandas as pd
import numpy as np
from wordfreq import zipf_frequency as zipf
from minicons import scorer
import scipy.stats as stats

# %% load the word onsets
word_onsets = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/sound_annotation_words_edit.tsv', sep='\t')

# %% add epoch counter & word frequency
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
        
    wfcounter.append(zipf(row['item'], 'nl'))
        
word_onsets['epoch'] = epochcounter
word_onsets['wf'] = wfcounter
word_onsets['epochtime'] = word_onsets['onset'] - ((1 + word_onsets['epoch'])*30 + word_onsets['epoch']*30)

# %% save this
word_onsets.to_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')

# %% edit: get surprisal and entropy using minicons
# load the word onsets
word_onsets = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')

# %% load the model (GPT2 small Dutch by GroNLP)
model = scorer.IncrementalLMScorer('GroNLP/gpt2-small-dutch', 'cpu')

#%% little def to iterate over the surprisal values
# not necessary as scorer now appears to have a lexical function rather than
# just the token
def iterate_surprisal_values(index, word, surprisal, token=None, value=None):
    
    if token == None:
        token = surprisal[index][0]
        value = surprisal[index][1]

    if token == word:
        # easiest situation, GPT2 did not 
        # split word into tokens
        return index, value

    elif word.startswith(token):
        # we loop over surprisal starting from the index value
        # to find the rest of the word 
        for subindex,(subtoken, subvalue) in enumerate(surprisal[index:]):
       
            if ''.join([token,subtoken]) == word:
                return index+subindex, value + subvalue
            
            # crucial: sometimes it may be three or even four tokens
            # so we have to loop multiple times
            elif word.startswith(''.join([token,subtoken])):
                return iterate_surprisal_values(index=index+subindex, 
                                                word=word,
                                                surprisal=surprisal,
                                                token=''.join([token,subtoken]),
                                                value=value+subvalue)
            
    else:
        # this means something is wrong
        raise ValueError(f'cannot find a match for {word}') 
        

# %% we score per epoch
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
word_onsets = word_onsets.drop('Unnamed: 0', axis=1) # remove unnecessary axis

# %% save it again
word_onsets.to_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')


# %% get some values for figure in methods

lexical = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntactic = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')
lexical['bottomup'] = syntactic['bottomup'].copy()
lexical['topdown'] = syntactic['topdown'].copy()

example_sentence = lexical.iloc[21:28]
example_sentence.to_csv('C:/Users/slaats/Documents/project2-ieeg-gamma/annotations/example_sentence_stats.csv')

# %% get the time-courses for this sentence
# get the envelope too
# onset: 38.072 seconds
# offset: 40.148 seconds
onset_sample = int(np.round(7.8 * 128))
offset_sample = int(np.round(10.2 * 128))

feature_df = pd.read_csv(f'{STIM_PATH}/feature_timecourses.csv')

selection = feature_df.iloc[onset_sample:offset_sample]

#%% plot the features
fig,ax=plt.subplots(nrows=7, sharex=True, figsize=(8,6))

colors = {'envelope': 'teal',
          'onset': 'mediumseagreen',
          'wf': 'green',
          'surprisal': 'orangered',
          'entropy': 'gold',
          'bottomup': 'mediumvioletred',
          'topdown': 'royalblue'}

ylabels = {'envelope': 'Envelope\npower (a.u.)',
           'onset': 'Word onset',
           'wf': 'Word frequency\n(Zipf)',
           'surprisal': 'Surprisal\n(bits)',
           'entropy': 'Entropy\n(bits)',
           'bottomup': 'Bottom-up\nnode counts',
           'topdown': 'Top-down\nnode counts'}

fts = ['envelope', 'onset', 'wf', 'surprisal', 'entropy', 'bottomup', 'topdown']

for ix, (a,ft) in enumerate(zip(ax,reversed(fts))):
    a.set_xmargin(0)
    a.plot(selection['Unnamed: 0']/128, selection[ft], color=colors[ft])
    
    a.spines['top'].set_visible(False)
    a.spines['right'].set_visible(False)
    a.set_ylabel(ylabels[ft], rotation='horizontal', horizontalalignment='right',
                 verticalalignment='center')
    
    
    if ix != len(fts)-1:
        a.get_xaxis().set_visible(False)
        a.spines['bottom'].set_visible(False)
        
    else:
        a.set_xlabel('Time (s)')
        
#sns.despine()
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/features_example_sentence.svg')


