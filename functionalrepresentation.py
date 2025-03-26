# -*- coding: utf-8 -*-
"""
Created on Tue Feb  4 14:02:15 2025

@author: slaats
"""
import skfda
import matplotlib.pyplot as plt
import pickle
from ieeg import TRF
import torch
import pandas as pd
import numpy as np
import scipy
from sklearn.preprocessing import minmax_scale

# %% feature dict
FEATURES = {"main_null":["envelope","onset","wf"],
            "main_surprisal":["envelope","onset","wf","surprisal"],
            "main_entropy":["envelope","onset","wf","entropy"],
            "main_distributional":["envelope","onset","wf","surprisal","entropy"],
            "main_topdown":["envelope","onset","wf","topdown"],
            "main_bottomup":["envelope","onset","wf","bottomup"],
            "main_leftcorner":["envelope","onset","wf","leftcorner"],
            "main_topdown_bottomup":["envelope","onset","wf","bottomup","topdown"],
            "main_topdown_leftcorner":["envelope","onset","wf","topdown","leftcorner"],
            "main_bottomup_leftcorner":["envelope","onset","wf","bottomup","leftcorner"],
            "main_syntax":["envelope","onset","wf","bottomup","topdown","leftcorner"],
            "main_surprisal_topdown":["envelope","onset","wf","surprisal","topdown"],
            "main_surprisal_bottomup":["envelope","onset","wf","surprisal","bottomup"],
            "main_surprisal_leftcorner":["envelope","onset","wf","surprisal","leftcorner"],
            "main_surprisal_topdown_bottomup":["envelope","onset","wf","surprisal","bottomup","topdown"],
            "main_surprisal_topdown_leftcorner":["envelope","onset","wf","surprisal","topdown","leftcorner"],
            "main_surprisal_bottomup_leftcorner":["envelope","onset","wf","surprisal","bottomup","leftcorner"],
            "main_surprisal_syntax":["envelope","onset","wf","surprisal","bottomup","topdown","leftcorner"],
            "main_entropy_topdown":["envelope","onset","wf","entropy","topdown"],
            "main_entropy_bottomup":["envelope","onset","wf","entropy","bottomup"],
            "main_entropy_leftcorner":["envelope","onset","wf","entropy","leftcorner"],
            "main_entropy_topdown_bottomup":["envelope","onset","wf","entropy","bottomup","topdown"],
            "main_entropy_topdown_leftcorner":["envelope","onset","wf","entropy","topdown","leftcorner"],
            "main_entropy_bottomup_leftcorner":["envelope","onset","wf","entropy","bottomup","leftcorner"],
            "main_entropy_syntax":["envelope","onset","wf","entropy","bottomup","topdown","leftcorner"],
            "main_distributional_topdown":["envelope","onset","wf","surprisal","entropy","topdown"],
            "main_distributional_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup"],
            "main_distributional_leftcorner":["envelope","onset","wf","surprisal","entropy","leftcorner"],
            "main_distributional_topdown_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup","topdown"],
            "main_distributional_topdown_leftcorner":["envelope","onset","wf","surprisal","entropy","topdown","leftcorner"],
            "main_distributional_bottomup_leftcorner":["envelope","onset","wf","surprisal","entropy","bottomup","leftcorner"],
            "main_distributional_syntax":["envelope","onset","wf","surprisal","entropy","bottomup","topdown","leftcorner"],
}

# %% open a subject TRF
resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/development'
datadir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/preprocessed'
subject = 'sub-24'
model = 'main_distributional_topdown_bottomup'
band = 'delta'

with open(f'{resultsdir}/{subject}-TRF-{band}-{model}.pkl', 'rb') as f:
    TRF_model = pickle.load(f)
    
TRF_model.plot_all()
    
# %% Fourier basis for functional description
# 21 basis is the same as Dou et al., 2024 (preprint)
# can try different values to reach the highest correlation
n_basis = 21
basis = skfda.representation.basis.FourierBasis(n_basis=n_basis)
basis.plot()
plt.show()

# %% Put data in datagrid
# we start with a single sensor
data = TRF_model['bottomup'].data[10,:]
gridpoints = TRF_model['bottomup'].times

fd = skfda.FDataGrid(data_matrix=data, grid_points=gridpoints)
fd.plot()

# %% functional representation of the TRF (H)
H = fd.to_basis(basis)
H.plot()

# this works!

# %% test it with ~*** math ***~
# result is not exactly the same (don't know why)
# but it gets close
def value(coef, x, val_no, T):  
    if val_no == 0:
        return coef * 1
    if val_no % 2 != 0:
        return coef * np.sin((val_no-1)*np.pi*x/T)
    else:
        return coef * np.cos((val_no)*np.pi*x/T)

values = np.zeros((n_basis, len(gridpoints)))
T = abs(gridpoints[0]) + gridpoints[-1] # duration
for i,coef in enumerate(H.coefficients[0]): #
    for t, timepoint in enumerate(gridpoints):
        x = timepoint #+ abs(gridpoints[0])
        values[i,t] = value(coef, x, i, T)

fig,ax=plt.subplots(nrows=1, ncols=2, figsize=(9,3))
ax[0].plot(values.T)
ax[1].plot(np.sum(values.T, 1))
      
# %% transform the functional representation of the TRF (H)
def transform_fourier_coefficients(coeffs, T, tau=0, phi=0, k=1):
    """
    Apply time shift (tau), phase shift (phi), and amplitude scaling (k) 
    to Fourier basis coefficients from scikit-fda.

    Parameters:
        coeffs (ndarray): Fourier coefficients in the form [Offset, A_1, B_1, A_2, B_2, ..., A_N, B_N]
        T (float): Period of the signal
        tau (float): Time shift (in seconds)
        phi (float): Phase shift (in radians)
        k (float): Amplitude scaling factor

    Returns:
        coeffs_transformed (ndarray): Transformed coefficients array
    """
    coeffs_transformed = coeffs.copy()  # Copy input to avoid modifying original
    
    if len(coeffs) < 2:
        return coeffs_transformed  # If only an offset term is present, return unchanged

    n_terms = (len(coeffs) - 1) // 2  # Number of (A_n, B_n) pairs
    n_vals = np.arange(1, n_terms + 1)

    A_n = coeffs[1::2]  # Extract cosine coefficients
    B_n = coeffs[2::2]  # Extract sine coefficients

    # Compute transformation
    cos_term = np.cos(2 * np.pi * n_vals * tau / T + phi)
    sin_term = np.sin(2 * np.pi * n_vals * tau / T + phi)

    A_n_new = k * (A_n * cos_term + B_n * sin_term)
    B_n_new = k * (B_n * cos_term - A_n * sin_term)

    # Store transformed coefficients back in the same format
    coeffs_transformed[1::2] = A_n_new
    coeffs_transformed[2::2] = B_n_new

    return coeffs_transformed

# Function to compute Fourier series representation
def fourier_series(t, coeffs, T):
    signal = np.zeros_like(t)
    
    # Extract coefficients
    offset = coeffs[0]  # Constant term
    n_terms = (len(coeffs) - 1) // 2  # Number of sine-cosine pairs
    n_vals = np.arange(1, n_terms + 1)

    A_n = coeffs[1::2]  # Cosine coefficients
    B_n = coeffs[2::2]  # Sine coefficients

    # Construct the Fourier series
    signal += offset
    for i, n in enumerate(n_vals):
        signal += A_n[i] * np.cos(2 * np.pi * n * t / T) + B_n[i] * np.sin(2 * np.pi * n * t / T)

    return signal

# %%
# Define transformations
tau = -0.2  # Time shift in seconds
phi = np.pi / 4  # Phase shift in radians
k = 1.5  # Amplitude scaling factor
T = abs(gridpoints[0]) + gridpoints[-1] # duration

# Apply the transformations
coeffs_transformed = transform_fourier_coefficients(H.coefficients[0], T, tau, phi, k)

# Compute original and transformed signals
signal_original = fourier_series(gridpoints, H.coefficients[0], T)
signal_transformed = fourier_series(gridpoints, coeffs_transformed, T)

# Plot the original and transformed signals
plt.figure(figsize=(10, 6))
plt.plot(gridpoints, signal_original, label="Original Signal", linestyle="--", color="blue")
plt.plot(gridpoints, signal_transformed, label=f"Transformed Signal (τ={tau}s, φ={round(phi,2)} rad, k={k})", color="red")
plt.xlabel("Time (t)")
plt.ylabel("Amplitude")
plt.title("Fourier Signal Transformation: Time Shift, Phase Shift, Amplitude Scaling")
plt.legend()
plt.grid(True)
plt.show()

# %% so, we want to use surprisal to predict the tau, phi, and k features.
# input: surprisal value
# output: tau, phi, and k weights
# hidden convolutional layer 


# %% estimation functions
import numpy as np
from scipy.signal import correlate

def estimate_tau(signal, trf, sampling_rate):
    """
    Estimate time shift tau using cross-correlation.
    
    Parameters:
    signal : ndarray - Observed response at word onset
    trf : ndarray - Canonical temporal response function
    sampling_rate : float - Sampling rate of the signal

    Returns:
    tau : float - Estimated time shift
    """
    correlation = correlate(signal, trf, mode="full")
    time_lags = np.arange(-len(signal) + 1, len(trf)) / sampling_rate
    tau = time_lags[np.argmax(correlation)]  # Find lag with max correlation
    return tau

def estimate_phi(signal, trf):
    """
    Estimate phase shift phi using Fourier transform.
    
    Parameters:
    signal : ndarray - Observed response at word onset
    trf : ndarray - Canonical temporal response function

    Returns:
    phi : float - Estimated phase shift (in radians)
    """
    fft_signal = np.fft.fft(signal)
    fft_trf = np.fft.fft(trf)

    phase_diff = np.angle(fft_signal) - np.angle(fft_trf)
    phi = np.mean(phase_diff)  # Average phase shift across frequencies
    return phi

def estimate_k(signal, trf, tau):
    """
    Estimate amplitude scaling factor k.
    
    Parameters:
    signal : ndarray - Observed heartbeat instance
    trf : ndarray - Canonical temporal response function
    tau : float - Estimated time shift

    Returns:
    k : float - Estimated amplitude scaling factor
    """
    trf_shifted = np.roll(trf, int(tau))  # Shift TRF by tau
    k = np.dot(signal, trf_shifted) / np.dot(trf_shifted, trf_shifted)
    return k

# %% Back to the TRF. Data and features
# load the data
with open(f'{datadir}/{subject}-{band}-epochs.pkl', 'rb') as f:
    epochs = pickle.load(f)
    
# features
features = FEATURES[model]
lexfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/lexicalfeatures.csv')
syntfeat = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/syntacticfeatures.csv')

lexfeat[['bottomup', 'topdown', 'leftcorner']] = syntfeat[['bottomup', 'topdown', 'leftcorner']]

# lexical predictors for the actual analysis
lexical = {feat: [] for feat in features}

for i,epoch in enumerate(epochs):
    feats = lexfeat.loc[lexfeat['epoch'] == i]
    N = epoch.data.shape[-1]
    nchan = epoch.data.shape[0]
    
    if 'envelope' in features:
        # read speech envelope
        # from file - for later
        env = np.load(f'C:/Users/slaats/Documents/data/ds003688/stimuli/annotations/sound/envelope-{i}.npy')
        
        if len(env) != N:
            env = np.pad(env, (0,N-len(env)), 'constant')        
            
        lexical['envelope'].append(env)
        
    # temporary zeros predictor
    tmp_wo = np.zeros((N))
    
    word_onset_as_index = np.array(np.round(feats['epochtime'].values * epochs.info['sfreq']), dtype=int)
    win = scipy.signal.windows.gaussian(epochs.info['sfreq'], std=0.015*epochs.info['sfreq'])
    
    if 'onset' in features:
        tmp_wo[word_onset_as_index] = 1
        lexical['onset'].append(np.apply_along_axis(np.convolve, 0, tmp_wo, win, 'same'))
    
    for ft in features:
        if ft in ['envelope', 'onset']:
            continue
        
        # demean the values
        vals = feats[ft].values
        #vals = vals - np.mean(vals, keepdims=True)
        
        tmp_ft = np.zeros((N))
        tmp_ft[word_onset_as_index] = vals
        
        # temporal smoother
        # for regularization together with speech envelope
        
        tmp_ft = np.apply_along_axis(np.convolve, 0, tmp_ft, win, 'same')
        
        # now we scale just like the envelope
        tmp_ft = minmax_scale(tmp_ft) #tmp_ft - np.mean(/ np.std(tmp_ft, keepdims=True)
        
        #plt.plot(tmp_ft)
        lexical[ft].append(tmp_ft)

# %%
H.basis.coordinate_basis_and_coefs(H.coefficients, 0)

# %%
H.domain_range
        
# %%now, how to obtain 'a', 'b' and 'c' parameters?
# a = amplitude modulation
# b = time-shift
# c = time-scale 

# 