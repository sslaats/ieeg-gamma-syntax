# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 14:30:37 2025

@author: slaats
"""
# %% 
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

import bambi as bmb
import pymc as pm
from pymc import HalfCauchy, Model, Normal, sample
import arviz as az
import scipy.stats as stats

from ieegTRFs.config import *

#%%
import mne
pd.options.mode.chained_assignment = None

subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ["SUBJECTS_DIR"] = subjects_dir

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
mode = None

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

# Get HCP MMP parcellation
#mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=subjects_dir, verbose=True)

# load the labels
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)


# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

# to do: change the order of operations
# now source space needs to be loaded 3x
for band in ['delta-phase', 'theta-phase']:
     
    allcoefs = []
    rvalscollect = []

    for subject in SUBJECTS:
        
        if subject == 'sub-09':
            continue
                
        # open the surface info for source level
        surface_info = mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')
        trans = mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif')
        
        # dataframe to aggregate the values
        all_rvals = np.zeros((len(labels), len(FEATURES.keys()), 8), dtype='object')
    
        # read source space
        if os.path.isfile(f'{subjects_dir}/{subject}/ico6-src.fif'):
            src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False)
            
        else:
            src = mne.setup_source_space(subject, 
                                         subjects_dir=subjects_dir)
            src.save(f'{subjects_dir}/{subject}/ico6-src.fif')
        
        # loop over the models to get all the reconstruction accuracy values
        for i,(model,features) in enumerate(FEATURES.items()):
                        
            rfname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-R2.npy'
            
            try:
                R_model = np.load(rfname)
            except FileNotFoundError:
                print(f'{subject}: {model} in {band} band does not exist')
                continue
    
            rvals = R_model.copy()
            
            # percentage of negative values
            #print(f'{subject}, {model}, {band}: {np.mean(rvals)}')
            
            # turn the values into an evoked
            evokedvals = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                         tmin=0.0,
                                         info=surface_info)
            
            # now we turn it into a stc
            stc = mne.stc_near_sensors(evokedvals,
                                       trans,
                                       subject,
                                       subjects_dir=subjects_dir,
                                       src=src,
                                       verbose=False
                                       )
            
            # morph to fsaverage
            morph = mne.compute_source_morph(src=src,
                                             subject_from=subject,
                                             subject_to='fsaverage',
                                             src_to=src_to,
                                             subjects_dir=subjects_dir,
                                             verbose=False)
            
            stc = morph.apply(stc)
                           
            # extract label R-value using mean
            ltc = mne.extract_label_time_course(stc, labels, src=src_to,
                                                mode=mode,
                                                allow_empty=True,
                                                verbose=False)
            
            if mode == None:
                # remove all zero-values and turn them into np.nan
                maxvals = []
                for lt in ltc:
                    # remove all zero-values (this means there was no sensor in these vertices)
                    nozero = lt.copy()[lt != 0]
                    if len(nozero) == 0:
                        maxvals.append(np.nan)
                    else:
                        maxvals.append(np.max(nozero))
                
                ltc = maxvals
                    
            all_rvals[:,i,3] = np.squeeze(ltc)
            all_rvals[:,i,2] = [lbl.name for lbl in labels]
            all_rvals[:,i,1] = [model]*len(labels)
            all_rvals[:,i,0] = [subject]*len(labels)
            all_rvals[:,i,4:] = [feat_dict[model]]*len(labels)
            
        rvalscollect.append(all_rvals) 
        
    tmp = np.vstack(rvalscollect)
    tmpreshape = tmp.reshape((tmp.shape[0]*tmp.shape[1]), tmp.shape[2])
    df_rvals = pd.DataFrame(data=tmpreshape,
                            columns=['subject', 'model', 'label', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
    df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']] = df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].astype('category')
    df_rvals['rvalue'] = df_rvals['rvalue'].astype('float')
    df_rvals['nof'] = np.sum(df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].values, axis=1) + 3 # total number of features in the model
    df_rvals.to_csv(f'{RES_PATH}/{band}-rvals-{mode}-R2.csv')

    del rvalscollect, tmp, tmpreshape
#%%
for band in ['delta-phase', 'theta-phase']:
    
    # load the rvalues
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    
    #  second type of analysis: fitting a linear mixed model on the large rvals    
    lnames = [l.name for l in labels]
    regression_tvals = []
    
    # loop over the labels
    for l in lnames:
        
        # subset the data
        # do not include the subjects that did not have sensors in this area
        dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
       # fig,ax=plt.subplots()
        #ax.hist(dt['rvalue'], bins=np.linspace(-0.002, 0.002, num=50))

        if len(dt['subject'].unique()) <= 2:
            # not enough data
            continue
                
        # random intercept only
        # a model with random slopes frequently does not converge        
        md = smf.mixedlm('rvalue ~ surprisal + entropy + bottomup + topdown', 
                         dt, groups = dt['subject'])
        mdf = md.fit()
    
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

        regression_tvals.append(np.vstack([[l]*4, ['surprisal', 'entropy', 'bottomup', 'topdown'], 
                                mdf.params.values[1:-1], mdf.tvalues.values[1:-1], 
                                mdf.pvalues.values[1:-1], [len(dt['subject'].unique())]*4, [normal]*4]).T)
            

    df_rtvals = pd.DataFrame(data=np.vstack(regression_tvals),
                             columns=['label', 'feature', 'coef', 'tvalue', 'pvalue', 'nsub', 'normal_residuals'])
    
    # store these too
    df_rtvals.to_csv(f'{RES_PATH}/{band}-rvals-gcoef-tvalues-{mode}-R2.csv')
   
#%% Bayesian analysis

# store the models
#bayes = dict.fromkeys(['delta', 'gamma', 'theta'])
    
for band in ['delta-phase', 'theta-phase']:   
    
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    
    lnames = df_rvals['label'].unique()
    bayes = dict.fromkeys(lnames)
    
    # loop over the labels
    for l in df_rvals['label'].unique():
        
        # subset the data
        # do not include the subjects that did not have sensors in this area
        dt = df_rvals.loc[(df_rvals['label'] == l) & (~pd.isna(df_rvals['rvalue']))]
                
      #  if len(dt['subject'].unique()) <= 2:
       #     continue
        
        # fit a bayesian model
        # we use t-distribution because the residuals were heavy tailed
        model = bmb.Model("rvalue ~ surprisal + entropy + bottomup + topdown +\
                          (1 | subject)", 
                          dt,
                          family="t",
                          priors=None,
                          link=None,
                          auto_scale=True,
                          center_predictors=True,
                          categorical = ['surprisal', 'entropy', 'bottomup', 'topdown'])
        
        idata = model.fit(tune=2000, draws=2000, init='adapt_diag', random_seed=42)
        summary = az.summary(idata, round_to=15)
        bayes[l] = [model, idata, summary]
        
    # store the results in a pickled file
    with open(f'{RES_PATH}/{band}-bayes-test.pkl', 'wb') as f:
        pickle.dump(bayes, f)
        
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

# %% stats on the TRFs 
for band in ['delta-phase', 'theta-phase']:   
    
    for subject in SUBJECTS:
        
        if subject == 'sub-09':
            continue
            
        # all features appear to affect model fit, so we load max model
        model = 'main_distributional_topdown_bottomup'
        
        with open(f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF-angles.pkl', 'rb') as f:
            TRF_angle = pickle.load(f)
            
        with open(f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-TRF-magnitudes.pkl', 'rb') as f:
            TRF_magnitude = pickle.load(f)
            
        TRF_angle.plot_all()
        TRF_magnitude.plot_all()
        
    