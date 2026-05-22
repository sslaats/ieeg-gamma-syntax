# -*- coding: utf-8 -*-
"""
Created on Wed May 20 13:35:01 2026

@author: slaats
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nibabel as nib
from scipy.spatial import cKDTree
import mne_bids

import mne
from ieegTRFs.config import *
import dipy

session = 'iemu'
datatype = 'ieeg'
task = 'film'
acquisition = 'clinical'

subject = SUBJECTS[int(sys.argv[1])]

def snap_to_surface(points_mm, surface, k=1):
    """
    points_mm: (N,3) array of electrode positions in native mm space
    surface: tuple of (verts, faces)
        verts: (V,3) array of surface vertices (also in native mm)
        faces: (F,3) connectivity (unused here, kept for completeness)
    Returns:
        snapped_pts: (N,3) array of the nearest vertex coordinates
    """
    tree = cKDTree(surface)
    dists, snapped_idx = tree.query(points_mm, k=k)
    snapped_pts = surface[snapped_idx]
    return snapped_pts, snapped_idx

def plot_overlay(image, compare, title, thresh=None):
    """Define a helper function for comparing plots.
    
    Obtained from: https://mne.tools/1.2/auto_tutorials/clinical/10_ieeg_localize.html#marking-the-location-of-each-electrode-contact
    Date: 20/05/2026
    """
    image = nib.orientations.apply_orientation(
        np.asarray(image.dataobj), nib.orientations.axcodes2ornt(
            nib.orientations.aff2axcodes(image.affine))).astype(np.float32)
    compare = nib.orientations.apply_orientation(
        np.asarray(compare.dataobj), nib.orientations.axcodes2ornt(
            nib.orientations.aff2axcodes(compare.affine))).astype(np.float32)
    if thresh is not None:
        compare[compare < np.quantile(compare, thresh)] = np.nan
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title)
    for i, ax in enumerate(axes):
        ax.imshow(np.take(image, [image.shape[i] // 2], axis=i).squeeze().T,
                  cmap='gray')
        ax.imshow(np.take(compare, [compare.shape[i] // 2],
                          axis=i).squeeze().T, cmap='gist_heat', alpha=0.5)
        ax.invert_yaxis()
        ax.axis('off')
    fig.tight_layout()
    return fig

use_zoom = False

# using zoom increases speed (a lot)
if use_zoom:
    zooms = dict(translation=5, rigid=5, affine=5, sdr=5)
    t='zoom'
else:
    zooms = None
    t='full'

# get the coordinates
electrodes_path = mne_bids.BIDSPath(subject=subject[-2:],
                                    session=session,
                                    suffix='electrodes',
                                    extension='tsv',
                                    datatype=datatype,
                                    acquisition=acquisition,
                                    root=DATA_PATH)
electrodes = pd.read_csv(str(electrodes_path), sep='\t', header=0, index_col=None)

# retain only the correct electrodes (the ones that were not rejected in preprocessing)

# coordinates are in ACPC (native MRI RAS)
coords = electrodes[['x', 'y', 'z']].values
ch_names = electrodes['name'].values

subj_array = np.array([subject] * len(ch_names))

# for the plotting on the native brain
# get the MRI
x = nib.load(os.path.join(f'{subjects_dir}/{subject}', 'mri', 'orig.mgz'))
vox_coords = mne.transforms.apply_trans(np.linalg.inv(x.affine), coords)
ras_coords = mne.transforms.apply_trans(x.header.get_vox2ras_tkr(), vox_coords) / 1000 # in m
    
# save the RAS coordinates as a csv
# save the positions
ras_positions = pd.DataFrame(data=np.vstack([np.array(subj_array),
                                              ch_names,
                                              ras_coords[:,0],
                                              ras_coords[:,1],
                                              ras_coords[:,2]],dtype=object).T,
                              columns=['subject', 'ch_name', 'x', 'y', 'z'])

ras_positions.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native.csv')

# project onto pial surface to account for brain shift/srhinking from the surgery
pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
ras_coords_mm = ras_coords * 1000
pial_pos_mm, pial_idx = snap_to_surface(ras_coords_mm, pial_surf[0])
pial_pos = pial_pos_mm / 1000 # back to meters

# save the pial coordinates
pial_positions = pd.DataFrame(data=np.vstack([np.array(subj_array),
                                              ch_names,
                                              pial_pos[:,0],
                                              pial_pos[:,1],
                                              pial_pos[:,2]],dtype=object).T,
                              columns=['subject', 'ch_name', 'x', 'y', 'z'])
pial_positions.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-native-pial.csv')

# for subjects with lesions, do not use the snapped versions
# as this results in noticeable distortions
# create a montage in MRI coordinate frame
if subject in ['sub-06', 'sub-24']:
    orig_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, ras_coords)}, coord_frame='mri')

else:
    # make a montage - mni coordinate frame
    orig_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, pial_pos)}, coord_frame='mri')
      
# project the electrodes onto the brain
orig_info = mne.create_info(list(ch_names), sfreq=128)
orig_info.set_channel_types({c:'ecog' for c in ch_names})
orig_info.set_montage(orig_montage)

# warp to fsaverage
# load the freesurfer brain maps
subject_brain = nib.load(f'{subjects_dir}/{subject}/mri/brain.mgz')
template_brain = nib.load(f'{subjects_dir}/fsaverage/mri/brain.mgz')
    
ba = plot_overlay(template_brain, subject_brain,
         title=f'{subject}\nAlignment with fsaverage before Affine Registration')
ba.savefig(f'{FIG_PATH}/project-to-fsaverage/{subject}-affine-before.svg')

# compute the registration between the brains
try:
    reg_affine = np.load(f'{subjects_dir}/{subject}/reg_affine.npy')
    sdr = dipy.align.read_mapping(f'{subjects_dir}/{subject}/sdr_morph.nii.gz', 
                                  f'{subjects_dir}/fsaverage/mri/brain.mgz',
                                  f'{subjects_dir}/{subject}/mri/brain.mgz')
    print('files loaded')
    
except:
    print('no files found, computing registration')
    reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
                moving=subject_brain, static=template_brain, zooms=zooms)
    np.save(f'{subjects_dir}/{subject}/reg_affine.npy', reg_affine)
    dipy.align.write_mapping(sdr_morph, f'{subjects_dir}/{subject}/sdr_morph.nii.gz')

# apply it
subject_brain_sdr = mne.transforms.apply_volume_registration(
            moving=subject_brain, static=template_brain, reg_affine=reg_affine, sdr_morph=sdr_morph)

aa = plot_overlay(template_brain, subject_brain_sdr, title=f'{subject}\nAlignment with fsaverage after Affine Registration ({t})')
aa.savefig(f'{FIG_PATH}/project-to-fsaverage/{subject}-affine-after-{t}.svg')

# use the T1 montage to warp the channels (in scanner RAs)
warped_montage = mne.preprocessing.ieeg.warp_montage(
    montage=orig_montage, moving=subject_brain, static=template_brain,
    reg_affine=reg_affine, sdr_morph=sdr_morph, verbose=True)

pos_warped = warped_montage.get_positions()
warped_coords = np.array([loc for ch_name, loc in pos_warped['ch_pos'].items()])
warped_chnames = np.array([ch_name for ch_name, loc in pos_warped['ch_pos'].items()])# have the ch_names in the same order

# save the warped positions
fsav_positions = pd.DataFrame(data=np.vstack([np.array(subj_array),
                                              warped_chnames,
                                              warped_coords[:,0],
                                              warped_coords[:,1],
                                              warped_coords[:,2]],dtype=object).T,
                              columns=['subject', 'ch_name', 'x', 'y', 'z'])

fsav_positions.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-fsaverage-affine-{t}.csv')

# project onto pial surface    
fpial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/fsaverage/surf/lh.pial')
fras_coords_mm = warped_coords * 1000
fpial_pos_mm, pial_idx = snap_to_surface(fras_coords_mm, fpial_surf[0])
fpial_pos = fpial_pos_mm / 1000

# save the positions
fsav_positions = pd.DataFrame(data=np.vstack([np.array(subj_array),
                                              warped_chnames,
                                              fpial_pos[:,0],
                                              fpial_pos[:,1],
                                              fpial_pos[:,2]],dtype=object).T,
                              columns=['subject', 'ch_name', 'x', 'y', 'z'])

fsav_positions.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-loc-fsaverage-affine-pial-{t}.csv')
