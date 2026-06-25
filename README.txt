
To run this analysis, the TRF features may be downloaded from https://osf.io/vf2dg/.
The stimulus is shared upon request by the authors of the dataset.

===============================================
Analysis steps: scripts with input and output
===============================================
-----------------------
0. Settings & functions
-----------------------
> ieegTRFs/config.py			[settings; change paths to use this code]
> ieegTRFs/utils.py			[general helper functions]
> ieegTRFs/ieeg.py			[functions specific to intracranial EEG]
> ieegTRFs/stats.py			[stats functions]
> ieegTRFs/get_participant.py		[helper function for bash scripts on HPC]

-----------------
1. Preprocessing
-----------------
> preprocessing-gamma-approaches.py	[filters and epochs the data]
> reconall.sh				[bash script to run Freesurfer's recon-all]
	
--------------------
2. Sensor locations
--------------------
> project.sh 				[bash script to run project.py]
> project.py				[aligns participant MRI to fsaverage & warps
						electrode locations]
> viz-projection.py			[creates plots of the alignment]

---------------------
3. Features
---------------------
> features.py				[creates time-courses of the TRF features]
> nodes.ipynb				[produces the node counts]

---------------------
4. Main TRF analysis
---------------------
> fit-main.sh 				[bash script to run fit-main.py]	
> fit-main.py				[fits the 16 main TRF models]
> stats-main-rvalues.py			[fits an OLS model to the R2 values to measure 
						feature contributions]
> viz-main-rvalues.py			[plots of R2 value results, correlations]
> viz-main-trfs.py			[performs 'clustering', plots of TRF waveform 
						results]
> video-main-trfs.py			[generates video of the TRF waveforms]

---------------------
5. Split TRF analysis
---------------------
> fit-split.sh				[bash script to run fit-split.py]
> fit-random-serial.sh			[bash script to run fit-random-serial.py]
> fit-split.py 				[fits random split TRF models for FEATURES_SPLIT]
> fit-random-serial.py			[fits 1000 random splits for all split TRF models]
> stats-split-rvalues.py		[computes the percentile of R2 relative to 1000 
						random split models]
> stats-split-trfs.py			[computes the percentile of the beta coefficient 
						difference for high-low relative to 1000 
						split models]
> viz-split-rvalues.py			[visualizes the significant electrodes]
> viz-split-trfs.py			[visualizes the TRF waveforms of the significant 
						electrodes, correlations]

---------------------
6. Other
---------------------
> participant-description.py		[prints a description of the participants]
> vif.py				[calculates and plots the variance inflation factor]
