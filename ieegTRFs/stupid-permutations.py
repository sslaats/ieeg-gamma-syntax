# -*- coding: utf-8 -*-
"""
Created on Thu Dec  4 14:36:33 2025

@author: slaats
"""
import numpy as np
import matplotlib.pyplot as plt

from ieegTRFs.stats import two_sided

rng = np.random.default_rng()

n_perm = 1000
n_elec = 1377

# %%
n_dict = {'nelson-gamma': {'surprisal': 246,
                           'entropy': 138,
                           'bottomup': 135,
                           'topdown': 137,
                           'n_total': 420,
                           'n_single': 237,
                           'n_syntax': 110,
                           'n_probability': 187,
                           'n_shared': 123,
                           'n_bottomup': 96,
                           'n_topdown': 98,
                           'n_syntax_shared': 39,
                           'n_surprisal': 172,
                           'n_entropy': 64,
                           'n_probability_shared': 74,
                           'n_bottomup_ex': 49,
                           'n_topdown_ex': 40,
                           'n_syntax_ex_shared': 21,
                           'n_surprisal_ex': 118,
                           'n_entropy_ex': 30,
                           'n_probability_ex_shared': 39                
            },
          'delta': {'surprisal': 288,
                    'entropy': 117,
                    'bottomup': 228,
                    'topdown': 208,
                    'n_total': 524,
                    'n_single': 304,
                    'n_syntax': 196,
                    'n_probability': 178,
                    'n_shared': 168,
                    'n_bottomup': 156,
                    'n_topdown': 136,
                    'n_syntax_shared': 72,
                    'n_surprisal': 229,
                    'n_entropy': 58,
                    'n_probability_shared': 59,
                    'n_bottomup_ex': 88,
                    'n_topdown_ex': 67,
                    'n_syntax_ex_shared': 41,
                    'n_surprisal_ex': 121,
                    'n_entropy_ex': 28,
                    'n_probability_ex_shared': 29                 
                    },
          'theta': {'surprisal': 164,
                    'entropy': 75,
                    'bottomup': 160,
                    'topdown': 145,
                    'n_total': 376,
                    'n_single': 241,
                    'n_syntax': 165,
                    'n_probability': 118,
                    'n_shared': 93,
                    'n_bottomup': 113,
                    'n_topdown': 98,
                    'n_syntax_shared': 47,
                    'n_surprisal': 136,
                    'n_entropy': 47,
                    'n_probability_shared': 28,
                    'n_bottomup_ex': 66,
                    'n_topdown_ex': 69,
                    'n_syntax_ex_shared': 30,
                    'n_surprisal_ex': 73,
                    'n_entropy_ex': 33,
                    'n_probability_ex_shared': 12                
                    }
        }

# %%
from itertools import chain, combinations
import math

def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)  # allows duplicate elements
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))

# %% LET'S LOOK AT THE LIKELIHOOD OF CO-OCCURRENCES
from ieegTRFs.config import *
import pandas as pd

combis = list([tuple(sorted(t)) for t in powerset(['surprisal', 'entropy', 'bottomup', 'topdown'])])
band_combidict = {}

for band, enumbers in n_dict.items():

    # load the values to find the observed
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    df_band['unique_ch_id'] = df_band['subject'] + '_' + df_band['ch_name']
    signi = df_band.loc[(df_band['coef'] >= 0)&(df_band['pvalue'] <= 0.05)]
    
    features_per_channel = {}
    for channel in signi['unique_ch_id'].unique():
        ch_data = signi.loc[signi['unique_ch_id'] == channel]
        features_per_channel[channel] = ch_data['feature'].values
    
    #  let's look at all possible combinations
    # concatenations
    ft_concat = []
    for ch,ft in features_per_channel.items():
        ft_concat.append(tuple(sorted(ft)))
        
    # a set of features   
    combicount = {combi:0 for combi in combis}
    
    for ch,ft in features_per_channel.items():
        combicount[tuple(sorted(ft))] += 1
        
    combidict = {}
    for combi in combis:
        if len(combi) < 1:
            continue # we skip the invidiual features
                        
        else:
            observed = combicount[combi]
            
            # let's calculate the probability of them co-occurring
            # use the probabilities
            probs = []
            if len(combi) == 1:
                p = enumbers[combi[0]] / n_elec
            
            else:
                for ft in combi:
                    prob = enumbers[ft] / n_elec #enumbers['n_total']
                    probs.append(prob)
                p = math.prod(probs)
            
            combidict[combi] = {'random': p*100,
                                'observed': observed}
        
    band_combidict[band] = combidict
    
    
# %%find all combinations and their numbers to see if it coincides with the calculations
from scipy.stats._resampling import two_sided

ft_map = {'surprisal': 0,
          'entropy': 1,
          'bottomup': 2,
          'topdown':3}

n_perm = 100000

band_distributional_combicount = {}
for band, enumbers in n_dict.items():
    
    print(band)
    
    n_total = enumbers['n_total']
    perm = np.zeros((n_elec,4))
    
    # number of individual electrodes sensitive to a specific feature
    perm[0:enumbers['surprisal'],0] = 1 # surprisal
    perm[0:enumbers['entropy'],1] = 1 # entropy
    perm[0:enumbers['bottomup'],2] = 1 # bottomup
    perm[0:enumbers['topdown'],3] = 1 # topdown

    # is the total amount of electrodes larger
    # or smaller than random given the number of times each feature occurs?
    # we permute per column
    perms = [np.array([rng.permutation(perm[:,x]) for x in range(0,4)]).T for i in range(0,n_perm)]
    
    # the number of rows that have at least one 1
    filt = [np.sum(prm, axis=1) >= 1 for prm in perms]
    Ndist = np.sum(np.vstack(filt), axis=1)
    
    # no, it is lower than random
    #fig,ax=plt.subplots(figsize=(4,3))
    #ax.hist(Ndist)
    #ax.axvline(x=n_total, color='red')
    #ax.set_xlabel('n electrodes')
    #ax.set_ylabel('n observations')
    
    # let's get a p-value
    both_pval = two_sided(Ndist, n_total, n_perm)
    #ax.set_title(f'{band}: sensitive channels\n(N = {n_total}, p = {np.round(both_pval, 3)})')
    #plt.tight_layout()
    
    print('Total N-electrodes given number of times per feature')
    print('random:', np.mean(Ndist), np.std(Ndist))
    print('observed:', n_total, f'pvalue: {both_pval}')
    
    distributional_combicount = {}
    for combi in combis:
        if len(combi) < 1:
            continue
        
        idx = np.array([ft_map[ft] for ft in combi])
        
        # this ensures we are looking at the EXCLUSIVE co-occurrence of features
        # so the sensor does not have any other features that are contributing
        # this corresponds to the way the observed values are counted
        if len(idx) < 4:
            non_idx = np.array([ft_map[ft] for ft in ft_map.keys() if ft not in combi])
            counts = [np.sum(                              
                        (np.sum(prm[:,idx], axis=1) == len(idx))&(np.sum(prm[:,non_idx], axis=1) == 0)
                            ) for prm in perms]
        
        else:
            counts = [np.sum(np.sum(prm[:,idx], axis=1) == len(idx)) for prm in perms]
        
        # now we get the number of rows (electrodes) that have '1' for all of the features
        # and 0 for the rest
        
        distributional_combicount[combi] = counts
        
      #  percentages = (np.array(counts)/n_elec)*100
        
        m = np.mean(counts)
        
        # now we print means and std
        obs = band_combidict[band][combi]["observed"]
        pval = two_sided(np.array(counts), obs, n_perm)
        
        if pval <= 0.05:
            sign = '*'
            
            if m < obs:
                direc = '+'
            elif m > obs:
                direc = '-'
            
        else:
            sign = ''
            direc = ''

        print(f'{", ".join([i for i in combi])}: RAND: m. {np.round(np.mean(counts), decimals=0)}, std. {np.round(np.std(counts), decimals=0)}, OBS: {np.round(obs,2)} (p = {np.round(pval, decimals=4)}), {direc}{sign}')
        band_distributional_combicount[band] = distributional_combicount
    
        
    print()

# %% having these values, we can check the distribution of different combinations in the random data
for band, permutation_results in band_distributional_combicount.items():
    print(band)
    observed_results = band_combidict[band]
    
    # combinations: syntax/probability vs syntax/syntax and probability/probability
    # relative to all shared electrodes
    tmp = [x for n,x in permutation_results.items() if len(n) > 1]
    
    # take the sums
    Nshared = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
    
    # get the share of both features
    tmp = [x for n,x in permutation_results.items() if (len(n) > 1)&(any([ft in ['surprisal','entropy'] for ft in n]))&(any([ft in ['bottomup','topdown'] for ft in n]))]
    Nboth = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
      
    null_ratios = [b/s for b,s in zip(Nboth, Nshared)]      
    
    obsNshared = n_dict[band]['n_total'] - n_dict[band]['n_single']
    obsNboth = n_dict[band]['n_shared']
    
    # now we get the observed ratio
    observed_ratio = obsNboth/obsNshared
    
    # THIS RATIO IS NOT DIFFERENT FROM WHAT WAS TO BE EXPECTED GIVEN THE NUMBER OF SIGNIFICANT ELECTRODES
    pvalue = two_sided(np.array(null_ratios), observed_ratio, n_perm)
    if pvalue <= 0.05:
        sign = '*'
    else:
        sign = ''
        
    print(f'Ratio for prob+syntax / all shared electrodes: TRUE: {np.round(observed_ratio, decimals=4)} RAND: {np.round(np.mean(null_ratios),decimals=4)}, {np.round(pvalue, decimals=5)}{sign}')
    
    # combinations: syntax/probability vs syntax/syntax and probability/probability
    # relative to all shared electrodes
    tmp = [x for n,x in permutation_results.items() if len(n) >= 1]
    
    # take the sums
    Nsens = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
    
    # get the share of both features
    tmp = [x for n,x in permutation_results.items() if (len(n) > 1)&(any([ft in ['surprisal','entropy'] for ft in n]))&(any([ft in ['bottomup','topdown'] for ft in n]))]
    Nboth = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
      
    null_ratios = [b/s for b,s in zip(Nboth, Nsens)]      
    
    obsNshared = n_dict[band]['n_total'] - n_dict[band]['n_single']
    obsNsens = n_dict[band]['n_total']
    
    # now we get the observed ratio
    observed_ratio = obsNshared/obsNsens
    
    # THIS RATIO IS NOT DIFFERENT FROM WHAT WAS TO BE EXPECTED GIVEN THE NUMBER OF SIGNIFICANT ELECTRODES
    pvalue = two_sided(np.array(null_ratios), observed_ratio, n_perm)
    if pvalue <= 0.05:
        sign = '*'
    else:
        sign = ''
        
    print(f'Ratio for prob+syntax / all sensitive electrodes: TRUE: {np.round(observed_ratio, decimals=4)} RAND: {np.round(np.mean(null_ratios),decimals=4)}, {np.round(pvalue, decimals=5)}{sign}')
    
    # what about ratio of overlap top-down and bottom-up given presence of both
    tmp = [x for n,x in permutation_results.items() if 'bottomup' in n or 'topdown' in n]
    Neither = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
    
    tmp = [x for n,x in permutation_results.items() if 'bottomup' in n and 'topdown' in n]
    Nboth = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]

    null_ratios = [b/e for b,e in zip(Nboth, Neither)]
    
    obsNeither = n_dict[band]['n_bottomup'] + n_dict[band]['n_topdown'] + n_dict[band]['n_syntax_shared']
    obsNboth = n_dict[band]['n_syntax_shared']
    observed_ratio = obsNboth/obsNeither
    pvalue = two_sided(np.array(null_ratios), observed_ratio, n_perm)
    
    if pvalue <= 0.05:
        sign = '*'
    else:
        sign = ''
    
    # top-down and bottom-up are actually shared way more often than expected at random
    print(f'Ratio for td+bu / all syntax electrodes: TRUE: {np.round(observed_ratio, decimals=4)} RAND: {np.round(np.mean(null_ratios),decimals=4)}, {np.round(pvalue, decimals=5)}{sign}')
    
    # now the same for surprisal and entropy
    # what about ratio of overlap top-down and bottom-up given presence of both
    tmp = [x for n,x in permutation_results.items() if 'surprisal' in n or 'entropy' in n]
    Neither = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
    
    tmp = [x for n,x in permutation_results.items() if 'surprisal' in n and 'entropy' in n]
    Nboth = [sum([x[prm_ix] for x in tmp]) for prm_ix in range(n_perm)]
    null_ratios = [b/e for b,e in zip(Nboth, Neither)]
    
    obsNeither = n_dict[band]['n_surprisal'] + n_dict[band]['n_entropy'] + n_dict[band]['n_probability_shared']
    obsNboth = n_dict[band]['n_probability_shared']
    observed_ratio = obsNboth/obsNeither
    pvalue = two_sided(np.array(null_ratios), observed_ratio, n_perm)
    
    if pvalue <= 0.05:
        sign = '*'
    else:
        sign = ''
    
    # top-down and bottom-up are actually shared way more often than expected at random
    print(f'Ratio for sur+ent / all prob electrodes: TRUE: {np.round(observed_ratio, decimals=4)} RAND: {np.round(np.mean(null_ratios),decimals=4)}, {np.round(pvalue, decimals=5)}{sign}')
    
    print()
    

# %% total number of sensitive electrodes
for band, enumbers in n_dict.items():
    
    print(band)
    
    n_total = enumbers['n_total']
    perm = np.zeros((n_elec,4))
    
    # number of individual electrodes sensitive to a specific feature
    perm[0:enumbers['surprisal'],0] = 1 # surprisal
    perm[0:enumbers['entropy'],1] = 1 # entropy
    perm[0:enumbers['bottomup'],2] = 1 # bottomup
    perm[0:enumbers['topdown'],3] = 1 # topdown

    # is the total amount of electrodes larger
    # or smaller than random given the number of times each feature occurs?
    # for some reason permuting like this does not work as expected:
    #perms = [rng.permutation(perm, axis=0) for i in range(0,n_perm)]
    
    perms = [np.array([rng.permutation(perm[:,x]) for x in range(0,4)]).T for i in range(0,n_perm)]

    # the number of rows that have at least one 1
    filt = [np.sum(prm, axis=1) >= 1 for prm in perms]
    Ndist = [sum(f) for f in filt]
    
    # no, it is lower than random
    fig,ax=plt.subplots(figsize=(4,3))
    ax.hist(Ndist)
    ax.axvline(x=n_total, color='red')
    ax.set_xlabel('n electrodes')
    ax.set_ylabel('n observations')
    
    # let's get a p-value
    both_pval = two_sided(np.array(Ndist), n_total, n_perm)
    ax.set_title(f'{band}: sensitive channels\n(N = {n_total}, p = {np.round(both_pval, 3)})')
    plt.tight_layout()
    
    print('Total N-electrodes given number of times per feature')
    print('random:', np.mean(Ndist), np.std(Ndist))
    print('observed:', n_total, f'pvalue: {both_pval}')
    
    # for all frequency bands, the number of sensitive channels is LOWER than what is expected
    # on the basis of the total number of effects - so features tend to
    # cluster together more frequently than expected
 #%%
    # next step: *within the sensitive electrodes*, what is random?
    perm_sub = perm[0:n_total, :] # we take only the top n rows that contain all the effects
    
    # now we need the permutations that have a SUM PER ROW that is at least 1
    
    perms_sub = [np.array([rng.permutation(perm_sub[:,x]) for x in range(0,4)]).T for i in range(0,n_perm)]
    
    sums = [np.sum(sub, axis=1) for sub in perms_sub]
    
    # filter out the correct permutations
    corr = [all(s >= 1) for s in sums]

    # first: is the number of electrodes that have a single feature larger than expected?
    # it is SMALLER than expected when looking at the total N electrodes... but since we
    # have 4 features, we should also see how it scales WITHIN the total N
    # the number of rows that have at least one 1
    filt = [[any([p == 1 for p in prm[i,:]]) for i in range(prm.shape[0])] for prm in perms_sub]
    Ndist = [sum(f) for f in filt]

    fig,ax=plt.subplots(figsize=(4,3))
    ax.hist(Ndist)
    ax.axvline(x=n_total, color='red')
    ax.set_xlabel('n electrodes')
    ax.set_ylabel('n observations')
    
    # let's get a p-value
    both_pval = two_sided(np.array(Ndist), n_total, n_perm)
    ax.set_title(f'{band}: sensitive channels\n(N = {n_total}, p = {np.round(both_pval, 3)})')
    plt.tight_layout()
    
    print('Expected number of electrodes given number of times per feature AND the number of electrodes')
    print('random:', np.mean(Ndist), np.std(Ndist))
    print('observed:', n_total, f'pvalue: {both_pval}')
#%%
    
    # is the number of 'probability' electrodes vs 'syntax' electrodes random?
    prob_filt = [[any([p == 1 for p in prm[i,[0,1]]]) for i in range(prm.shape[0])] for prm in perms] # perms_sub
    synt_filt = [[any([p == 1 for p in prm[i,[2,3]]]) for i in range(prm.shape[0])] for prm in perms] # perms_sub
    both_tmp = [np.vstack([p,s]).T for p,s in zip(prob_filt,synt_filt)]
    both_filt = [[sum(prm[i,:]) == 2 for i in range(prm.shape[0])] for prm in both_tmp]
    
    Nprob = [sum(f) for f in prob_filt]
    Nsynt = [sum(f) for f in synt_filt]
    Nboth = [sum(f) for f in both_filt]
    
    obs_prob = enumbers['n_probability']+enumbers['n_shared']
    obs_synt = enumbers['n_syntax']+enumbers['n_shared']
    obs_both = enumbers['n_shared']

    fig,ax=plt.subplots(figsize=(9,3), ncols=3, sharey=True)
    ax[0].hist(Nprob, color='orange', alpha=0.5)
    ax[0].axvline(x=enumbers['n_probability']+enumbers['n_shared'], color='orange')
    ax[0].set_title(f"Probability\n(N= {obs_prob}, p = {np.round(two_sided(np.array(Nprob),obs_prob, n_perm), 5)})")
    ax[0].set_ylabel('n observations')
    ax[0].set_xlabel('n electrodes')
    
    ax[1].hist(Nsynt, color='dodgerblue', alpha=0.5)
    ax[1].axvline(x=enumbers['n_syntax']+enumbers['n_shared'], color='dodgerblue')
    ax[1].set_title(f"Syntax\n(N = {obs_synt}, p = {np.round(two_sided(np.array(Nsynt),obs_synt, n_perm), 5)})")
    ax[1].set_xlabel('n electrodes')

    ax[2].hist(Nboth, color='yellowgreen', alpha=0.5)
    ax[2].axvline(x=enumbers['n_shared'], color='yellowgreen')
    ax[2].set_title(f"Shared\n(N= {obs_both}, p = {np.round(two_sided(np.array(Nboth),obs_both, n_perm), 5)})")
    ax[2].set_xlabel('n electrodes')

    plt.suptitle(band)
    plt.tight_layout()
    
    # there are more syntax-sensitive electrodes than expected randomly in delta and theta, meaning that top-down
    # and bottom-up are separated more frequently than you'd expect at random!
    # the number of probability-sensitive electrodes is as expected, so they occur together about as often
    # as expected given the number of sensitive channels
    # the number of shared electrodes is smaller than expected randomly, suggesting that
    # syntax and probability occur together less frequently than you would expect based on the number of sensitive channels
    
    # now we repeat the same but for EXCLUSIVE electrodes
    # is the number of 'probability' electrodes vs 'syntax' electrodes random?
    prob_filt = [[(sum(prm[i,[0,1]])>= 1)&(sum(prm[i,[2,3]]) == 0) for i in range(prm.shape[0])] for prm in perms] # _sub
    synt_filt = [[(sum(prm[i,[2,3]])>= 1)&(sum(prm[i,[0,1]]) == 0) for i in range(prm.shape[0])] for prm in perms] # _sub
    both_filt = [[(sum(prm[i,[2,3]])>= 1)&(sum(prm[i,[0,1]]) >= 1) for i in range(prm.shape[0])] for prm in perms] # _sub
   # both_tmp = [np.vstack([p,s]).T for p,s in zip(prob_filt,synt_filt)]
  #  both_filt = [[sum(prm[i,:]) == 2 for i in range(prm.shape[0])] for prm in both_tmp]
    
    Nprob = [sum(f) for f in prob_filt]
    Nsynt = [sum(f) for f in synt_filt]
    Nboth = [sum(f) for f in both_filt]
    
    obs_prob = enumbers['n_probability']
    obs_synt = enumbers['n_syntax']
    obs_both = enumbers['n_shared']

    fig,ax=plt.subplots(figsize=(9,3), ncols=3, sharey=True)
    ax[0].hist(Nprob, color='orange', alpha=0.5)
    ax[0].axvline(x=obs_prob, color='orange')
    ax[0].set_title(f"Ex. probability\n(N = {obs_prob}, p = {np.round(two_sided(np.array(Nprob),obs_prob, n_perm), 5)})")
    ax[0].set_ylabel('n observations')
    ax[0].set_xlabel('n electrodes')
    
    ax[1].hist(Nsynt, color='dodgerblue', alpha=0.5)
    ax[1].axvline(x=obs_synt, color='dodgerblue')
    ax[1].set_title(f"Ex. syntax\n(N = {obs_synt}, p = {np.round(two_sided(np.array(Nsynt),obs_synt, n_perm), 5)})")
    ax[1].set_xlabel('n electrodes')

    # this plot should be the same as the third panel in the previous plot
    ax[2].hist(Nboth, color='yellowgreen', alpha=0.5)
    ax[2].axvline(x=enumbers['n_shared'], color='yellowgreen')
    ax[2].set_title(f"Shared\n(N = {obs_both}, p = {np.round(two_sided(np.array(Nboth),enumbers['n_shared'], n_perm), 5)})")
    ax[2].set_xlabel('n electrodes')

    plt.suptitle(band)
    plt.tight_layout()

#%%
test1 = np.array([[0,0,1,1,0],
         [1,1,0,0,1]]).T

# how many permutations are there in total?
# for each column, the number is: 2^number_of_ones (after that it's x1)
# so, for the first row that is 2^288 
    
# how many permutations can we make that lead to all sums being more than one?
def permute_to_sums(test_array,rng,axis=1):
    
    # to retain the margins on the unspecified axis, we permute within column/row
    if axis==1:
        permuted = np.array([rng.permutation(test_array[:,x]) for x in range(0,test_array.shape[1])])
    elif axis==0:
        permuted = np.array([rng.permutation(test_array[x,:]) for x in range(0,test_array.shape[0])])
    else:
        raise ValueError()
        
    # now we test whether the margins on the specified axis
    sums = np.sum(test_array,axis=axis)
    if all(sums >= 1):
        return sums, permuted
    else:
        return permute_to_sums(test_array, rng, axis)
    
testsums, testperm = permute_to_sums(test1, rng, axis=1)

# %% now let's see if we can do this for perm_sub
import sys
print(sys.getrecursionlimit())

#%%
sys.setrecursionlimit(50000)

largesums, largeperm = permute_to_sums(perm_sub,rng,axis=1)