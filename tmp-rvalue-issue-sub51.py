# -*- coding: utf-8 -*-
"""
Created on Fri May 16 11:21:43 2025

@author: slaats
"""
#%%
not_normal = []
for l in lnames:
    
    # subset the data
    # do not include the subjects that did not have sensors in this area
    dt = df_rvals.loc[(df_rvals['label'] == l) & (df_rvals['rvalue'] != 0)]
    
    if len(dt['subject'].unique()) <= 1:
        continue
    
    # check for normality
    shapres = stats.shapiro(dt['rvalue'])
    
    # second test
    agostest = stats.normaltest(dt['rvalue'])
    
  #  if shapres.pvalue < 0.05:
   
    if agostest.pvalue < 0.05: 
         
        print(f'{l} not normal: stat = {np.round(shapres.statistic, 4)}, p = {np.round(shapres.pvalue, 4)}')
        not_normal.append(l)
        
#%%
for subject in SUBJECTS:
    fig,ax=plt.subplots()
    dt = df_rvals.loc[df_rvals['subject'] == subject]
    dt = dt[dt['rvalue'] != 0]
    ax.hist(dt['rvalue'], bins=np.linspace(0.0, 0.1, num=50), alpha=0.7)
    ax.set_title(subject)
    
#ax.legend(SUBJECTS)
#%%
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

vlim = 0.1

dt = df_rvals.loc[(df_rvals['subject'] == 'sub-51')]

# Setting up the colormap
cmap = plt.get_cmap('seismic')
norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)

# create a scalar mappable
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

# map the t-values onto the colormap
values_for_cmap = [float(t) for t in dt['rvalue'].values]
values_for_cmap.sort()

# get colors corresponding to values
colors = sm.to_rgba(values_for_cmap)

for label in dt['label'].unique():

    for model in FEATURES.keys():
    
    fig,axes=plt.subplots()
    
    for label in lnames:
        
        
    
    

for column,model in zip(axes,dt['model'].unique()):
    for row,label in zip(column,lnames):
        row.set_axis_off()
        
        sel = dt.loc[(dt['model']==model) & (dt['label']==label), 'rvalue'].values[0]
        idx = np.where(values_for_cmap == sel)
        row.fill_between([0,1],0, 1, color=colors[idx])

#%%        

ppdir = f'{RES_PATH}/{subject}'

# surface info
surface_info = mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif')
trans = mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif')
# surface_info = mne.io.read_info(f'{ppdir}/{subject}-surface-info.fif')
# trans = mne.read_trans(f'{resultsdir}/{subject}/{subject}-trans.fif')

src = mne.read_source_spaces(f'{DATA_PATH}/derivatives/freesurfer/subjects/{subject}/ico6-src.fif')
    

# dataframe to aggregate the values
nsensors = surface_info['nchan']  
all_rvals = np.zeros((nsensors, len(FEATURES.keys()), len(FEATURES['main_distributional_topdown_bottomup'])), dtype='object')

surfig,surfax = plt.subplots(figsize=(len(FEATURES)*3,3), ncols=len(FEATURES))

fg,xs = plt.subplots()

# loop over the models to get all the reconstruction accuracy values
for i,(model,features) in enumerate(FEATURES.items()):
                
    rfname = f'{ppdir}/{subject}-{band}-{model}-mae-R.npy'
    
    try:
        R_model = np.load(rfname)
    except FileNotFoundError:
        print(f'{subject}: {model} in {band} band does not exist')
        continue
 
    rvals = R_model.copy()
    
    xs.hist(rvals,alpha=0.6)
    print(np.mean(rvals))
    
    alpha =  np.load(f'{ppdir}/{subject}-{band}-{model}-mae-alpha.npy')

    # let's plot the model
    evokval = mne.EvokedArray(data=np.expand_dims(rvals,1),
                              tmin=0.0,
                              info=surface_info)


    # now we turn it into a stc
    stc = mne.stc_near_sensors(evokval,
                               trans,
                               subject,
                               subjects_dir=subjects_dir,
                               src=src
                               )
  

    cbar = True if i == 0 else False
    
    # plot the brain
    brain = mne.viz.plot_source_estimates(stc,
                                          subject,
                                          surface='white',
                                          clim={'kind':'value',
                                                'lims':[-vlim,0,vlim]},
                                          colormap='coolwarm',
                                          colorbar=cbar,
                                          background='white',
                                          cortex='bone',
                                          )
        
    f = brain.screenshot()
    
    surfax[i].imshow(f)
    surfax[i].set_axis_off()
    surfax[i].set_title(f'{model}, {np.round(alpha,2)}')
        
plt.tight_layout()
        
