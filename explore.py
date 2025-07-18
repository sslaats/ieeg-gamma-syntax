# -*- coding: utf-8 -*-
"""
Created on Tue May 27 10:58:52 2025

@author: slaats
"""
from ieegTRFs.config import *
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

mode = None
band = 'gamma'
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
lnames = df_rvals['label'].unique()

# %% # for each subject, we examine the effect of each of the features
# first method: mean across models that do- and do not contain a feature
vmax,vmin = np.max(df_rvals['rvalue']), np.min(df_rvals['rvalue'])

# not enough is around max so we will set it lower
vmax = 0.1

for subject in SUBJECTS:

    if subject == 'sub-09':
        continue
    
    # initialize plot
    fig,axes=plt.subplots(nrows=3, ncols=len(feats), figsize=(14,6),
                          sharex=True,sharey=True)
        
    for ax,feat in zip(axes[0], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Avg across models')
            
        yesfeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals[feat]==1)&
                                (~pd.isna(df_rvals['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        nofeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals[feat]==0)&
                                (~pd.isna(df_rvals['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)
        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
        
       # ax.hist(yesfeat['rvalue'].values, color='tomato', 
        #        bins=np.linspace(vmin,vmax,20),alpha=0.6)
       # ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
       # ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
        #        bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
        if feat == 'topdown':
            ax.legend(['_s', '_x', 'ft present', 'ft absent', 'difference'])
        
        ax.set_title(feat)
        
    
                
    for ax,feat in zip(axes[1], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Minimal models')
        
        yesfeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals['model']==f'main_{feat}')&
                                (~pd.isna(df_rvals['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        nofeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals['model']=='main_null')&
                                (~pd.isna(df_rvals['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
        #ax.hist(yesfeat['rvalue'].values, color='tomato', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
      #  ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
       #         bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
         #       bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
     #   ax.set_title(feat)
    
    for ax,feat in zip(axes[2], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Maximal models')
        
        yesfeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals['model']=='main_distributional_topdown_bottomup')&
                                (~pd.isna(df_rvals['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        notfeats = feats.copy()
        notfeats.remove(feat)
                
        nofeat = df_rvals.loc[(df_rvals['subject']==subject)&
                                (df_rvals[feat]==0)&
                                (df_rvals[notfeats[0]]==1)&
                                (df_rvals[notfeats[1]]==1)&
                                (df_rvals[notfeats[2]]==1)&
                                (~pd.isna(df_rvals['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)
        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
      #  ax.hist(yesfeat['rvalue'].values, color='tomato', 
       #         bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
         #       bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
      #  ax.set_title(feat)
    
    plt.suptitle(subject)
    
    
# %% now we check the same for the best 25% of channels
from ieegTRFs.ieeg import see_label

for subject in SUBJECTS:

    if subject == 'sub-09':
        continue
    
    df = df_rvals.loc[(df_rvals['subject'] == subject)&(~pd.isna(df_rvals['rvalue']))
                      &(df_rvals['label'] != '???-lh')]
    
    # first, calculate mean over all models
    chmeans = df.groupby(['label']).aggregate(rmeans=pd.NamedAgg('rvalue', 'mean'))
    chmeans.reset_index(inplace=True)

    # estimate 75% percentile
    chs = chmeans.loc[chmeans['rmeans'] >= np.percentile(chmeans['rmeans'], 75), 'label']

    # plot
    see_label(list(chs.values))
    
    # subset
    df = df.loc[df['label'].isin(chs)]
    
    # initialize plot
    fig,axes=plt.subplots(nrows=3, ncols=len(feats), figsize=(14,6),
                          sharex=True,sharey=True)
        
    for ax,feat in zip(axes[0], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Avg across models')
            
        yesfeat = df.loc[(df[feat]==1)&(~pd.isna(df['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        nofeat = df.loc[(df[feat]==0)&(~pd.isna(df['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)
        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
        
       # ax.hist(yesfeat['rvalue'].values, color='tomato', 
        #        bins=np.linspace(vmin,vmax,20),alpha=0.6)
       # ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
       # ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
        #        bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
        if feat == 'topdown':
            ax.legend(['_s', '_x', 'ft present', 'ft absent', 'difference'])
        
        ax.set_title(feat)
        
    
                
    for ax,feat in zip(axes[1], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Minimal models')
        
        yesfeat = df.loc[(df['model']==f'main_{feat}')&
                                (~pd.isna(df['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        nofeat = df.loc[(df['model']=='main_null')&
                                (~pd.isna(df['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
        #ax.hist(yesfeat['rvalue'].values, color='tomato', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
      #  ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
       #         bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
         #       bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
     #   ax.set_title(feat)
    
    for ax,feat in zip(axes[2], feats):
        if feat == 'surprisal':
            ax.set_ylabel('Maximal models')
        
        yesfeat = df.loc[(df['model']=='main_distributional_topdown_bottomup')&
                                (~pd.isna(df['rvalue']))]
        
        yesmean = np.mean(yesfeat['rvalue'].values)
        
        notfeats = feats.copy()
        notfeats.remove(feat)
                
        nofeat = df.loc[(df[feat]==0)&
                                (df[notfeats[0]]==1)&
                                (df[notfeats[1]]==1)&
                                (df[notfeats[2]]==1)&
                                (~pd.isna(df['rvalue']))]
        
        nomean = np.mean(nofeat['rvalue'].values)
        
        difmean = np.mean(yesfeat['rvalue'].values-nofeat['rvalue'].values)
        
        sns.kdeplot(data=yesfeat, x='rvalue', color='tomato',ax=ax)
        sns.kdeplot(data=nofeat, x='rvalue', color='cornflowerblue',ax=ax)
        
      #  ax.hist(yesfeat['rvalue'].values, color='tomato', 
       #         bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(nofeat['rvalue'].values, color='cornflowerblue', 
         #       bins=np.linspace(vmin,vmax,20),alpha=0.6)
        #ax.hist(yesfeat['rvalue'].values-nofeat['rvalue'].values, color='gold', 
         #       bins=np.linspace(-0.005,0.02,30),alpha=0.6)
        
        ax.axvline(yesmean, color='tomato', ls='--')
        ax.axvline(nomean, color='cornflowerblue', ls='--')
        ax.axvline(difmean, color='gold', ls='--')
        
      #  ax.set_title(feat)
    
    plt.suptitle(subject)
    
# %% let's see if we can make a model comparison approach
best_models = {}

# first simple: we take the mean over participants and select the best one for
# that label
for label in df_rvals['label'].unique():
    
    dl = df_rvals.loc[(df_rvals['label'] == label)&(~pd.isna(df_rvals['rvalue']))]
    
    # check the number of subjects
    nsubj = len(dl['subject'].unique())
    
    if nsubj <= 2:
        continue
    
    # means
    dlmeans = dl.copy().groupby(by=['model']).aggregate(rmeans=pd.NamedAgg('rvalue', 'mean'))
    dlmeans.reset_index(inplace=True)
    
    # sort the models
    sortmeans = dlmeans.copy().sort_values(by='rmeans', ascending=False)
    sortmeans.reset_index(inplace=True)
    
    best_models[label] = [sortmeans.iloc[0]['model'], sortmeans.iloc[0]['rmeans']]
        
    print(f"{label}: {sortmeans.iloc[0]['model']} ({np.round(sortmeans.iloc[0]['rmeans'], 4)}, {nsubj} sub)")

# %% let's try a minimalist or maximalist approach per label now 
from scipy.stats import permutation_test

def ttest_rel_no_p(x,y):
    t, _ = scipy.stats.ttest_rel(x,y)
    return t

#statfun = lambda x,y: scipy.stats.ttest_rel(x,y) #1samp(x-y, 0)

for label in df_rvals['label'].unique():
    if label == '???-lh':
        continue
    
    dl = df_rvals.loc[(df_rvals['label'] == label)&(~pd.isna(df_rvals['rvalue']))]
    
    # check the number of subjects
    nsubj = len(dl['subject'].unique())
    
    if nsubj <= 2:
        # not enough data
        continue
    
    for feat in feats:
        # mean comparison
       # yesfeat = dl.loc[dl[feat]==1].groupby(by=['subject']).aggregate(rvalue=pd.NamedAgg('rvalue', 'mean'))
       # yesfeat.reset_index(inplace=True)
    
        #nofeat = dl.loc[dl[feat]==0].groupby(by=['subject']).aggregate(rvalue=pd.NamedAgg('rvalue', 'mean'))
        #nofeat.reset_index(inplace=True)
        
        # minimalist comparison
      #  yesfeat = dl.loc[dl['model']==f'main_{feat}']
       # nofeat = dl.loc[dl['model']=='main_null']
       
       # maximalist comparison
        yesfeat = dl.loc[dl['model']=='main_distributional_topdown_bottomup']
        
        notfeats = feats.copy()
        notfeats.remove(feat)
        
        nofeat = dl.loc[(dl[feat]==0)&(dl[notfeats[0]]==1)&
                                (dl[notfeats[1]]==1)&
                                (dl[notfeats[2]]==1)]
                
        result = permutation_test(data=(yesfeat['rvalue'].values,nofeat['rvalue'].values),
                                statistic=ttest_rel_no_p,
                                permutation_type='samples',
                                n_resamples=1000,
                                random_state=42)
        
        if result.pvalue <= 0.05:
            if result.statistic > 0:                
                print(label, feat, result.statistic, result.pvalue)
            
#%% now let's do model comparison per label using permutations
from scipy.stats import f_oneway
import statsmodels.api as sm
from statsmodels.stats.anova import AnovaRM


def f_oneway_no_p(*samples):
    f, _ = f_oneway(*samples, axis=0, nan_policy='propagate')
    return f

def f_multiway_no_p(data, depvar, subject, within):
    mdl = AnovaRM(data=data, depvar=depvar, subject=subject, within=within)
    aov = mdl.fit()
    return aov
    

# goal: for each label, choose the best model
for label in df_rvals['label'].unique():
    if label == '???-lh':
        continue
    
    dl = df_rvals.loc[(df_rvals['label'] == label)&(~pd.isna(df_rvals['rvalue']))]
    
    # check the number of subjects
    nsubj = len(dl['subject'].unique())
    
    if nsubj <= 2:
        # not enough data
        continue
    
    # permutation anova
    
    
    # first, we remove all features
    yesfeat = dl.loc[dl['model']=='main_distributional_topdown_bottomup']
    nofeat = dl.loc[dl['model']=='main_null']
    
    # compare
    result = permutation_test(data=(yesfeat['rvalue'].values,nofeat['rvalue'].values),
                            statistic=ttest_rel_no_p,
                            permutation_type='samples',
                            n_resamples=1000,
                            random_state=42)
    
    if result.statistic > 0:
        # the full model is better
        
    else:
        # no difference, we keep only the smallest model
    
    # then, we remove bottom-up
       
    # first, we compare all the models that have three features (6 in total)
    threefs = dl.loc[dl['nof'] == 6]
    dt_for_av = [threefs.loc[threefs['model'] == model, 'rvalue'].values for model in threefs['model'].unique()]
    
    result = permutation_test(data=dt_for_av,
                              statistic=f_oneway_no_p,
                              permutation_type='samples',
                              n_resamples=1000,
                              random_state=42)
    
    if result.pvalue > 0.05:
        # no difference between groups
        # pick the highest one numerically
        mnidx = np.argmax([np.mean(dt) for dt in dt_for_av])
        model_threevals = 'main_entropy_topdown_bottomup'
        
    
    # we select the best one and compare the largest model
    # if the largest model is better, we stop here
    # if the three features model is better, we continue
    # then, we compare the two-features models with the remaining features
    # then 
    
# %% linear model with permutation test
# Permutation test

    
# %%

t, p, h = lmer_permutation_test(dt, n_permutations=3000)


#%% fit one line per participant, do a t-test on that
"""
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

for band in ['gamma', 'delta', 'theta']:
    # load the rvalues
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    
    lnames = df_rvals['label'].unique()

    allcoefs = []
    
    for subject in df_rvals['subject'].unique():
        sensor_coefs = []
        # fit a linear model on each of the labels
        
        for l in lnames:
            dt = df_rvals.loc[(df_rvals['subject'] == subject)
                              &(~pd.isna(df_rvals['rvalue']))
                              &(df_rvals['label'] == l)]
            
            if len(dt) == 0:
                sensor_coefs.append([0,0,0,0])
                continue
            
            reg = linear_model.LinearRegression()
            reg.fit(dt[feats], dt['rvalue'])
            sensor_coefs.append(reg.coef_)
        
        sensor_array = np.vstack(sensor_coefs) # shape: n_channels, n_features
        allcoefs.append(sensor_array)
            
    # do a t-test on the individual coefficients
    # to see if the coefficients are different from zero
    tvals = []
    
    for lix,label in enumerate(lnames):
            
        for fix,feature in enumerate(feats):
            
            rdat = []
            nsub = 0
            
            # the minus one is because sub-09
            # has been skipped
            for six in list(range(len(SUBJECTS)-1)):
                dt = allcoefs[six][lix,fix]
                if dt == 0:
                    continue
                else:
                    rdat.append(dt)
                    nsub += 1
                
            dat = np.asarray(rdat)
            
            if nsub <= 2:
              #  tvals.append(np.array([feature,label.name,0,0,0]))
              # do not perform a t-test if only one subject is
              # included
                continue
            
            # ttest
            t, pval = stats.ttest_1samp(dat, 0)
            tvals.append(np.array([feature,label,t,pval,nsub]))
            
    # save the results
    df_tvals = pd.DataFrame(data=np.vstack(tvals), columns=['feature','label','tvalue', 'pvalue', 'nsub'])
    df_tvals.to_csv(f'{RES_PATH}/{band}-rvals-icoef-tvalues-{str(mode)}-R2.csv')
         """
         
# %%  fitting a linear mixed model on the large rvals
import os
import numpy as np
import pandas as pd
import pickle

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn import linear_model    
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.graphics.gofplots import qqplot

#import bambi as bmb
#import pymc as pm
#from pymc import HalfCauchy, Model, Normal, sample
#import arviz as az
import scipy.stats as stats

from ieegTRFs.config import *
import mne

pd.options.mode.chained_assignment = None

subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ["SUBJECTS_DIR"] = subjects_dir

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
mode = None
take = None

# feature matrix
feat_dict = dict.fromkeys(FEATURES)

for model,features in FEATURES.items():
    feat_vector = np.zeros((len(feats)))
    if 'surprisal' in features:
        feat_vector[0] = 1
    if 'entropy' in features:
        feat_vector[1] = 1
    if 'bottomup' in features:
        feat_vector[2] = 1
    if 'topdown' in features:
        feat_vector[3] = 1

    feat_dict[model] = feat_vector
#%%
for band in ['gamma', 'delta', 'theta']:
    # load the rvalues
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    
    
    lnames = [l.name for l in labels]
    regression_tvals = []
    
    # loop over the labels
    for l in lnames:
        
        # subset the data
        # do not include the subjects that did not have sensors in this area
        dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
        
       # fig,ax=plt.subplots()
        #ax.hist(dt['rvalue'], bins=np.linspace(-0.01, 0.01, num=50))
       # ax.set_ylim(0,80)
        
        if len(dt['subject'].unique()) <= 2:
            # not enough data for this parcel
            continue
                
        # random intercept only
        # a model with random slopes frequently does not converge        
        md = smf.mixedlm('rvalue ~ surprisal + entropy + bottomup + topdown', 
                         dt, groups = dt['subject'])
        mdf = md.fit()
        
        # permutation test to check for significance
    
       # md = sm.OLS(endog=dt['rvalue'], exog=dt[['surprisal', 'entropy','bottomup', 'topdown']].astype(bool))    
        #mdf = md.fit()
    
        # check for normality in the residuals
        shapres = stats.shapiro(mdf.resid)
        
        normal = None
        
        if shapres.pvalue > 0.05:
            normal = True

        if shapres.pvalue <= 0.05:
            normal = False
            print(f'Residuals not normally distributed in {l}')
            
         #   fig,axes=plt.subplots(nrows=2)
          #  axes[0].hist(mdf.resid)
           # qqplot(mdf.resid, line='45', fit=True,ax=axes[1])
            #plt.suptitle(l)
                   
        # fit a mixed model with random slopes per subject
        #md = smf.mixedlm('rvalue ~ surprisal + entropy + bottomup + topdown', 
         #                dt, groups = dt['subject'], re_formula = '~ surprisal + entropy + bottomup + topdown' )
        #mdf = md.fit(method=['lbfgs'], reml=True)

        regression_tvals.append(np.vstack([[l]*4, ['surprisal', 'entropy', 'bottomup', 'topdown'], 
                                mdf.params.values[1:-1], mdf.tvalues.values[1:-1], 
                                mdf.pvalues.values[1:-1], [len(dt['subject'].unique())]*4, [normal]*4]).T)
            

    df_rtvals = pd.DataFrame(data=np.vstack(regression_tvals),
                             columns=['label', 'feature', 'coef', 'tvalue', 'pvalue', 'nsub', 'normal_residuals'])
    
    # store these too
    df_rtvals.to_csv(f'{RES_PATH}/{band}-rvals-gcoef-tvalues-{str(mode)}-R2.csv')
"""
# %% Permutation analysis - starting from the maximal model
from scipy.stats import permutation_test, ttest_rel

def ttest_rel_no_p(x,y):
    t, _ = ttest_rel(x,y)
    return t

feats = ['surprisal', 'entropy', 'bottomup', 'topdown']

for band in ['delta', 'theta', 'gamma']:
    
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-{take}-R2.csv')
    lnames = df_rvals['label'].unique()
    tvals = []
    
    for label in lnames:
        if label == '???-lh':
            continue
        
        dl = df_rvals.loc[(df_rvals['label'] == label)&(~pd.isna(df_rvals['rvalue']))]
        
        # check the number of subjects
        nsubj = len(dl['subject'].unique())
        
        if nsubj <= 2:
            # not enough data
            continue
        
        for feat in feats:
          
           # maximalist comparison
           # we compare the largest model (with all features)
           # to a model that has all features but the one we are interested in
            yesfeat = dl.loc[dl['model']=='main_distributional_topdown_bottomup']
            
            notfeats = feats.copy()
            notfeats.remove(feat)
            
            nofeat = dl.loc[(dl[feat]==0)&(dl[notfeats[0]]==1)&
                                    (dl[notfeats[1]]==1)&
                                    (dl[notfeats[2]]==1)]
                    
            result = permutation_test(data=(yesfeat['rvalue'].values,nofeat['rvalue'].values),
                                    statistic=ttest_rel_no_p,
                                    permutation_type='samples',
                                    n_resamples=1000,
                                    random_state=42)
            
            tvals.append(np.array([feat,label,result.statistic,result.pvalue,nsubj]))
            
    # save the results
    df_tvals = pd.DataFrame(data=np.vstack(tvals), columns=['feature','label','tvalue', 'pvalue', 'nsub'])
    df_tvals.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-{take}-R2.csv')
           
#%% Bayesian analysis
# store the models
#bayes = dict.fromkeys(['delta', 'gamma', 'theta'])
    
"""
      
# %%
        model.plot_priors()
       az.plot_trace(idata)
        axes = az.plot_posterior(idata, var_names=['surprisal', 'entropy', 'topdown', 'bottomup'])
        plt.suptitle(l)
            
        

        # check for normality in the residuals
        shapres = stats.shapiro(mdf.resid)
        
        normal = None
        
        if shapres.pvalue > 0.05:
            normal = True

        if shapres.pvalue <= 0.05:
            normal = False
            print(f'Residuals not normally distributed in {l}')
            
           # fig,axes=plt.subplots(nrows=2)
           # axes[0].hist(mdf.resid)
           # qqplot(mdf.resid, line='45', fit=True,ax=axes[1])
           # plt.suptitle(l)
                   
        # fit a mixed model with random slopes per subject
        #md = smf.mixedlm('rvalue ~ surprisal + entropy + bottomup + topdown', 
         #                dt, groups = dt['subject'], re_formula = '~ surprisal + entropy + bottomup + topdown' )
        #mdf = md.fit(method=['lbfgs'], reml=True)

        tvals.append(np.vstack([[l]*4, ['surprisal', 'entropy', 'bottomup', 'topdown'], 
                                mdf.params.values[1:-1], mdf.tvalues.values[1:-1], 
                                mdf.pvalues.values[1:-1], [len(dt['subject'].unique())]*4, [normal]*4]).T)
        
    df_rtvals = pd.DataFrame(data=np.vstack(tvals),
                             columns=['label', 'feature', 'coef', 'tvalue', 'pvalue', 'nsub', 'normal_residuals'])
    
    # store these too
    df_rtvals.to_csv(f'{RES_PATH}/{band}-rvals-gcoef-tvalues-{mode}.csv')

    """

