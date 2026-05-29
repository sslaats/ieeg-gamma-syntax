# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 14:39:23 2024

@author: slaats
"""
import pandas as pd
import numpy as np
import scipy
from sklearn.preprocessing import minmax_scale
from scipy.fftpack import next_fast_len
from itertools import chain, combinations
from ieegTRFs.config import *

FEATURES = {"main_null":["envelope","onset","wf"],
            "main_surprisal":["envelope","onset","wf","surprisal"],
            "main_entropy":["envelope","onset","wf","entropy"],
            "main_distributional":["envelope","onset","wf","surprisal","entropy"],
            "main_topdown":["envelope","onset","wf","topdown"],
            "main_bottomup":["envelope","onset","wf","bottomup"],
            "main_topdown_bottomup":["envelope","onset","wf","bottomup","topdown"],
            "main_surprisal_topdown":["envelope","onset","wf","surprisal","topdown"],
            "main_surprisal_bottomup":["envelope","onset","wf","surprisal","bottomup"],
            "main_surprisal_topdown_bottomup":["envelope","onset","wf","surprisal","bottomup","topdown"],
            "main_entropy_topdown":["envelope","onset","wf","entropy","topdown"],
            "main_entropy_bottomup":["envelope","onset","wf","entropy","bottomup"],
            "main_entropy_topdown_bottomup":["envelope","onset","wf","entropy","bottomup","topdown"],
            "main_distributional_topdown":["envelope","onset","wf","surprisal","entropy","topdown"],
            "main_distributional_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup"],
            "main_distributional_topdown_bottomup":["envelope","onset","wf","surprisal","entropy","bottomup","topdown"]
            }

def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)  # allows duplicate elements
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))

def lag_matrix(data, lag_samples=(-1, 0, 1), filling=np.nan, drop_missing=False):
    """
    AUTHOR: HUGO WEISSBART
    
    Helper function to create a matrix of lagged time series.

    The lag can be arbitrarily spaced. Check other functions to create series of lags
    whether they are contiguous or sparsely spanning a time window :func:`lag_span` and
    :func:`lag_sparse`.

    Parameters
    ----------
    data : ndarray (nsamples x nfeats)
        Multivariate data
    lag_samples : list
        Shift in _samples_ to be applied to data. Negative shifts are lagged in the past,
        positive shits in the future, and a shift of 0 represents the data array as it is
        in the input `data`.
    filling : float
        What value to use to fill entries which are not defined (Default: NaN).
    drop_missing : bool
        Whether to drop rows where filling occured.

    Returns
    -------
    lagged : ndarray (nsamples_new x nfeats*len(lag_samples))
        Matrix of lagged time series.

    Raises
    ------
    ValueError
        If ``filling`` is set by user and ``drop_missing`` is ``True`` (it should be one or
        the other, the error is raised to avoid this confusion by users).

    Example
    -------
    >>> data = np.asarray([[1,2,3,4,5,6],[7,8,9,10,11,12]]).T
    >>> out = lag_matrix(data, (0,1))
    >>> out
    array([[ 1.,  7.,  2.,  8.],
            [ 2.,  8.,  3.,  9.],
            [ 3.,  9.,  4., 10.],
            [ 4., 10.,  5., 11.],
            [ 5., 11.,  6., 12.],
            [ 6., 12., nan, nan]])

    """
    if not np.isnan(filling) and drop_missing:
        raise ValueError("Dropping missing values or filling them are two mutually exclusive arguments!")

    dframe = pd.DataFrame(data)

    cols = []
    for lag in lag_samples:
        #cols.append(dframe.shift(-lag))
        cols.append(dframe.shift(lag))

    dframe = pd.concat(cols, axis=1)
    dframe.fillna(filling, inplace=True)
    if drop_missing:
        dframe.dropna(inplace=True)

    return dframe.values

def lag_span(tmin, tmax, sfreq):
    """
    AUTHOR: HUGO WEISSBART
    
    Create an array of lags spanning the time window [tmin, tmax].

    Parameters
    ----------
    tmin : float
        In seconds
    tmax : float
    srate : float
        Sampling rate

    Returns
    -------
    lags : 1d array
        Array of lags in _samples_

    """
    sample_min, sample_max = int(np.ceil(tmin * sfreq)), int(np.ceil(tmax * sfreq))
    return np.arange(sample_min, sample_max)

def signal_envelope(signal, sfreq, cutoff=20., comp_factor=1./3, resample=512):
    """
    Compute envelope of input (speech) signal with Hilbert: abs > low-pass 
    
    Reference used: https://github.com/Hugo-W/pyEEG/blob/master/pyeeg/utils.py

    Parameters
    ----------
    signal : ndarray (nsamples,)
        1-dimensional input signal.
    sfreq : float
        sampling rate of the input signal in Hz.
    cutoff : float, optional
        cutoff frequency in Hz. The default is 20..
    comp_factor : float, optional
        compression factor to be used. The default is 1./3.
    resample : float, optional
        sampling rate of output in Hz. The default is 512.

    Returns
    -------
    env : ndarray (nsamples_env,)
        (speech) envelope

    """
    out = abs(scipy.signal.hilbert(signal, N=next_fast_len(len(signal))))[:len(signal)]
    
    # Non linear compression before filtering to avoid NaN
    out = np.power(out + np.finfo(float).eps, comp_factor)
    
    # Design low-pass filter
    atten = 60 # attenuation in dB
    ripples = 1e-3 # ripples
    bandwidth = 10 
    
    order = 2./3.*np.log10(1./10/ripples/atten)*sfreq*bandwidth
    order = int(order)
    
    ntaps = order + (order%2-1)

    b = scipy.signal.firwin(ntaps, cutoff, fs=sfreq)
    
    # Filter with convolution
    out = scipy.signal.convolve(np.pad(out, (len(b) // 2, len(b) // 2), mode='edge'),
                        b, mode='valid')
    
    # resample
    if resample:
        if not 2*cutoff < resample < sfreq:
            raise ValueError(f"resampling rate must be > {cutoff}.1f Hz")
        if sfreq//resample == sfreq/resample:
            env = scipy.signal.resample_poly(out, 1, sfreq//resample)
            
        else:
            dur = (len(signal)-1)/sfreq
            new_n = int(np.ceil(resample * dur))
            env = scipy.signal.resample(out, new_n)
            
    # scale the output
    return minmax_scale(env)

def complex_correlation(true_phase, y_pred_sin, y_pred_cos):
    """
    Computes the squared complex correlation (R²) between predicted and true phase
    across multiple sensors.
 
    Parameters:
    -----------
    true_phase : ndarray, shape (n_times, n_sensors)
        Ground truth phase (in radians) per sensor.
    y_pred_sin : ndarray, shape (n_times, n_sensors)
        Predicted sin(phase) per sensor.
    y_pred_cos : ndarray, shape (n_times, n_sensors)
        Predicted cos(phase) per sensor.
 
    Returns:
    --------
    r2_complex : ndarray, shape (n_sensors,)
        Complex R² values for each sensor (between 0 and 1).
    """
    # True unit vectors: shape (n_times, n_sensors)
    z_true = np.exp(1j * true_phase)
 
    # Predicted vectors: shape (n_times, n_sensors)
    z_pred = y_pred_cos + 1j * y_pred_sin
 
    # Elementwise complex dot product, mean over time
    r_complex = np.mean(np.conj(z_true) * z_pred, axis=0)
 
    # Return squared magnitude (R² analogue)
    return np.abs(r_complex) ** 2

def _rgb(x, y, z):
    """Transform x, y, z values into RGB colors.
    CODE FROM MNE.
    """
    rgb = np.array([x, y, z]).T
    rgb -= rgb.min(0)
    rgb /= np.maximum(rgb.max(0), 1e-16)  # avoid div by zero
    return rgb