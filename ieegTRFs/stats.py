# -*- coding: utf-8 -*-
"""
Created on Wed May 28 14:46:18 2025

@author: slaats
"""
import scipy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_rel
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from joblib import Parallel, delayed
import tqdm

warnings.simplefilter('ignore', ConvergenceWarning)

def ttest_rel_no_p(x,y):
    t, _ = scipy.stats.ttest_rel(x,y)
    return t

def f_oneway_no_p(*samples):
    f, _ = scipy.stats.f_oneway(*samples, axis=0, nan_policy='propagate')
    return f

def two_sided(null_distribution, observed, n_permutations):
    # p-value calculation, reference: scipy.stats
    # https://github.com/scipy/scipy/blob/v1.15.3/scipy/stats/_resampling.py#L0-L1
  
    cmps_less = null_distribution <= observed
    pvalues_less = (np.sum(cmps_less, axis=0) + 1.) / (n_permutations + 1.)
    
    cmps_greater = null_distribution >= observed
    pvalues_greater = (np.sum(cmps_greater, axis=0) + 1.) / (n_permutations + 1.)
    
    pvalues = np.minimum(pvalues_less, pvalues_greater) * 2
    pvalues = np.clip(pvalues, 0, 1)
    return pvalues

def permute_within_subjects(df, features=['surprisal', 'entropy', 'bottomup', 'topdown']):
    df_perm = df.copy()
    for subject in df['subject'].unique(): 
        rows = df_perm['subject'] == subject
        for ft in features:
            df_perm.loc[rows, ft] = np.random.permutation(df_perm.loc[rows, ft].values)
    return df_perm

def _permute_lmer(df, features=['surprisal', 'entropy', 'bottomup', 'topdown'],
                  fmla='rvalue ~ surprisal + entropy + bottomup + topdown', groups='subject'):
    
    df_perm = permute_within_subjects(df, features)
    
    try:
        fit_perm = smf.mixedlm(fmla, df_perm, groups=groups).fit(disp=False)        
        return fit_perm
    except:
        return None
    
def _permute_ols(df, features=['surprisal', 'entropy', 'bottomup', 'topdown'],
                  fmla='rvalue ~ surprisal + entropy + bottomup + topdown'):
    
    df_perm = permute_within_subjects(df, features)
    
    try:
        fit_perm = smf.ols(fmla, df_perm).fit()
        return fit_perm
    except:
        return None
    
def ols_permutation_test(df, fmla='rvalue ~ surprisal + entropy + bottomup + topdown',
                          n_permutations=1000, features=['surprisal', 'entropy', 'bottomup', 'topdown']):
    """
    computes a permutation test for an OLS model.

    Parameters
    ----------
    df : pd.DataFrame
        Data for analysis.
    fmla : str, optional
        Formula for the MixedLM. The default is 'rvalue ~ surprisal + entropy + bottomup + topdown'.
    groups : str, optional
        Groups for random intercept. The default is 'subject'.
    n_permutations : int, optional
        Number of permutations. The default is 1000.
    features : list of str, optional
        The features to obtain t- and p-values for. The default is ['surprisal', 'entropy', 'bottomup', 'topdown'].

    Returns
    -------
    observed_t : pd.Series 
        t-value from the MixedLM for each feature
    p_values : pd.Series
        p-value obtained from permutation for each feature
    null_distribution: dict
        t-values obtained by permuting
    """
    # fit the model
    mdf = smf.ols(fmla, data=df).fit(disp=False)
    observed_t = mdf.tvalues
    coef = mdf.params
    
    # gather t-values in dict
    #null_distribution = {term: [] for term in observed_t.index}
    
    fit_perms = Parallel(n_jobs=12, prefer='threads')(delayed(_permute_ols)(
        df, features, fmla)
        for _ in tqdm.tqdm(range(n_permutations)))
    
    null_distribution = {term: [f.tvalues.get(term, np.nan) for f in fit_perms] for term in observed_t.index}
        
    p_values = {}
       
    for term, values in null_distribution.items():
        values = np.array(values)
        obs = observed_t[term]
        p_values[term] = two_sided(values, obs, n_permutations)
            
    return coef, observed_t, pd.Series(p_values), null_distribution

def lmer_permutation_test(df, fmla='rvalue ~ surprisal + entropy + bottomup + topdown', groups='subject',
                          n_permutations=1000, features=['surprisal', 'entropy', 'bottomup', 'topdown']):
    """
    computes a permutation test for a MixedLM.

    Parameters
    ----------
    df : pd.DataFrame
        Data for analysis.
    fmla : str, optional
        Formula for the MixedLM. The default is 'rvalue ~ surprisal + entropy + bottomup + topdown'.
    groups : str, optional
        Groups for random intercept. The default is 'subject'.
    n_permutations : int, optional
        Number of permutations. The default is 1000.
    features : list of str, optional
        The features to obtain t- and p-values for. The default is ['surprisal', 'entropy', 'bottomup', 'topdown'].

    Returns
    -------
    observed_t : pd.Series 
        t-value from the MixedLM for each feature
    p_values : pd.Series
        p-value obtained from permutation for each feature
    null_distribution: dict
        t-values obtained by permuting
    """
    # fit the model
    md = smf.mixedlm(fmla, df, groups=groups)
    mdf = md.fit(disp=False)
    observed_t = mdf.tvalues
    coef = mdf.params
    
    # gather t-values in dict
    #null_distribution = {term: [] for term in observed_t.index}
    
    fit_perms = Parallel(n_jobs=12, prefer='threads')(delayed(_permute_lmer)(
        df, features, fmla, groups)
        for _ in tqdm.tqdm(range(n_permutations)))
    
    null_distribution = {term: [f.tvalues.get(term, np.nan) for f in fit_perms] for term in observed_t.index}
        
    p_values = {}
       
    for term, values in null_distribution.items():
        values = np.array(values)
        obs = observed_t[term]
        p_values[term] = two_sided(values, obs, n_permutations)
            
    return coef, observed_t, pd.Series(p_values), null_distribution

def rvals_split_against_random(results, all_randvals, randi,
                       band, parcel, model, subs):
    
    rand_results = [i[randi] for i in all_randvals]
    
    # perform a t-test
    t = ttest_rel(np.squeeze(np.asarray(results)), np.squeeze(np.asarray(rand_results)))
    
    return {
            'band': band,
            'label': parcel,
            'model': model,
            'random_idx': randi,
            'statistic': t.statistic[0] if hasattr(t.statistic, '__len__') else t.statistic,
            'pvalue': t.pvalue[0] if hasattr(t.pvalue, '__len__') else t.pvalue,
            'df': t.df[0] if hasattr(t.df, '__len__') else t.df,
            'subjects': list(subs)
        }
    