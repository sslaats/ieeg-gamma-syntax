# -*- coding: utf-8 -*-
"""
Created on Wed May 20 13:35:01 2026

@author: slaats
"""
import numpy as np
import matplotlib.pyplot as plt

import nibabel as nib
import nilearn.plotting
from dipy.align import resample
from scipy.spatial import cKDTree
import mne_bids

import mne
from ieegTRFs.config import *

session = 'iemu'
datatype = 'ieeg'
task = 'film'
acquisition = 'clinical'

surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}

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

# %% Try TKR > scanner RAs > transform > scanner RAs > TKR
brain_kwargs = dict(cortex='low_contrast', alpha=0.7, background='white', units='m', size=(800,1600))

for subject in SUBJECTS[0:1]:
   
    fig,ax=plt.subplots(ncols=4, figsize=(12,5))
    plt.suptitle(subject)
    
    # get the coordinates
    electrodes_path = mne_bids.BIDSPath(subject=subject[-2:],
                                        session=session,
                                        suffix='electrodes',
                                        extension='tsv',
                                        datatype=datatype,
                                        acquisition=acquisition,
                                        root=DATA_PATH)
    electrodes = pd.read_csv(str(electrodes_path), sep='\t', header=0, index_col=None)
    
    # coordinates are in ACPC (native MRI RAS)
    coords = electrodes[['x', 'y', 'z']].values
    ch_names = electrodes['name'].values
    
    # for the plotting on the native brain
    # get the MRI
    x = nib.load(os.path.join(f'{subjects_dir}/{subject}', 'mri', 'orig.mgz'))
    vox_coords = mne.transforms.apply_trans(np.linalg.inv(x.affine), coords)
    ras_coords = mne.transforms.apply_trans(x.header.get_vox2ras_tkr(), vox_coords) / 1000 # in m
    
    # Here: from voxel directly to scanner RAs
    #T1_ras_coords = coords / 1000 # in m
    
    # make a montage for the conversion
    #T1_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, T1_ras_coords)}, coord_frame='mri')
    #T1_montage.add_estimated_fiducials(subject, subjects_dir)
    
    # make a montage - mni coordinate frame
    orig_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, ras_coords)}, coord_frame='mri')
    orig_montage.add_estimated_fiducials(subject, subjects_dir)
   # orig_montage.add_mni_fiducials()
       
    # visualize the tkr coordinates
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Before Projection', **brain_kwargs)
        
    brain.add_foci(ras_coords, color='blue', scale_factor=0.4)
    img = brain.screenshot()
    brain.close()
    ax[0].imshow(img)
    ax[0].set_title('Before projection')
    ax[0].set_axis_off()
    
    # project onto pial surface
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    ras_coords_mm = ras_coords * 1000
    pial_pos, pial_idx = snap_to_surface(ras_coords_mm, pial_surf[0])
    
    # plot those too    
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir, 
                          views=['lateral', 'medial'], title='After Projection', **brain_kwargs)

    brain.add_foci(pial_pos/1000, color='red', scale_factor=0.4)
    img2 = brain.screenshot()
    brain.close()
    
    ax[1].imshow(img2)
    ax[1].set_title('After projection')
    ax[1].set_axis_off()
    
    # warp to fsaverage
    # load the freesurfer brain maps
    subject_brain = nib.load(f'{subjects_dir}/{subject}/mri/brain.mgz')
    template_brain = nib.load(f'{subjects_dir}/fsaverage/mri/brain.mgz')
        
    plot_overlay(template_brain, subject_brain,
             title=f'{subject}\nAlignment with fsaverage before Affine Registration')
    
    # FOR SPEED, REMOVE AFTER
    zooms = dict(translation=5, rigid=5, affine=5, sdr=5)

    # compute the registration between the brains
    reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
                moving=subject_brain, static=template_brain, zooms=zooms)
    
    # apply it
    subject_brain_sdr = mne.transforms.apply_volume_registration(
                moving=subject_brain, static=template_brain, reg_affine=reg_affine, sdr_morph=sdr_morph)
    
    plot_overlay(template_brain, subject_brain_sdr, title=f'{subject}\nAlignment with fsaverage after Affine Registration')
    
    # use the T1 montage to warp the channels (in scanner RAs)
    tmp_warped = mne.preprocessing.ieeg.warp_montage(
        montage=orig_montage, moving=subject_brain, static=template_brain,
        reg_affine=reg_affine, sdr_morph=sdr_morph, verbose=True)

    # turn this one into TKR space for usage
    pos_warped = tmp_warped.get_positions()
    warped_coords = np.array([loc for ch_name, loc in pos_warped['ch_pos'].items()])
    #xf = nib.load(os.path.join(f'{subjects_dir}/fsaverage', 'mri', 'orig.mgz'))
    #warped_vox_coords = mne.transforms.apply_trans(np.linalg.inv(template_brain.affine), warped_coords)
    #warped_ras_coords = mne.transforms.apply_trans(template_brain.header.get_vox2ras_tkr(), warped_vox_coords) #
    
    # make a montage - mni coordinate frame
    #warped_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, warped_ras_coords)}, coord_frame='mni_tal')
    #warped_montage.add_mni_fiducials()
       
    '''
    # make the volume plots
    elec_image = mne.preprocessing.ieeg.make_montage_volume(orig_montage,
                                                            subject_brain)
    warped_elec_image = mne.preprocessing.ieeg.make_montage_volume(tmp_warped,
                                                            template_brain)
    nilearn.plotting.plot_glass_brain(elec_image)
    nilearn.plotting.plot_glass_brain(warped_elec_image)
    '''
    
    #%plot the positions
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)
    
    fsavbrain.add_foci(warped_coords, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=False)

    img3 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[2].imshow(img3)
    ax[2].set_title('Warped to fsaverage')
    ax[2].set_axis_off()
    
    '''
    # now we snap them to the surface
    ##################################################################
    # load epochs for the participant to obtain info structure
    # we can use this to get a better estimate of where the electrodes should be
    with https://mne.tools/stable/generated/mne.preprocessing.ieeg.project_sensors_onto_brain.html
    fname = f'{DATA_PATH}/derivatives/preprocessed/{subject}-nelson-gamma-epochs.pkl'
    
    try:
        with open(fname, 'rb') as f:
            epochs = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: epochs delta band does not exist')
        continue
                
    info = epochs.info
    del epochs
    '''
    
    # project onto pial surface    
    fpial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/fsaverage/surf/lh.pial')
    fras_coords_mm = warped_coords * 1000
    fpial_pos, pial_idx = snap_to_surface(fras_coords_mm, fpial_surf[0])
    
    #%plot the positions
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)
    
    fsavbrain.add_foci(fpial_pos/1000, hemi='lh', color='red', scale_factor=0.4, coords_as_verts=False)

    img4 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[3].imshow(img4)
    ax[3].set_title('Warped & projected\nto fsaverage')
    ax[3].set_axis_off()
    
    plt.tight_layout()
    
    fig.savefig(f'{FIG_PATH}/{subject}-fsaverage-map.svg')

   # orig_montage.plot(kind='3d', show=True)
   # warped_montage.plot(kind='3d', show=True)

# %% start from the raw recordings
brain_kwargs = dict(cortex='low_contrast', alpha=0.7, background='white', units='m', size=(800,1600))

for subject in SUBJECTS[2:4]:
    fig,ax=plt.subplots(ncols=3)
    plt.suptitle(subject)
    
    # get the coordinates
    electrodes_path = mne_bids.BIDSPath(subject=subject[-2:],
                                        session=session,
                                        suffix='electrodes',
                                        extension='tsv',
                                        datatype=datatype,
                                        acquisition=acquisition,
                                        root=DATA_PATH)
    electrodes = pd.read_csv(str(electrodes_path), sep='\t', header=0, index_col=None)
    
    # coordinates are in ACPC (native MRI RAS)
    coords = electrodes[['x', 'y', 'z']].values
    ch_names = electrodes['name'].values
    
    # for the plotting on the native brain
    # get the MRI
    x = nib.load(os.path.join(f'{subjects_dir}/{subject}', 'mri', 'orig.mgz'))
    vox_coords = mne.transforms.apply_trans(np.linalg.inv(x.affine), coords)
    ras_coords = mne.transforms.apply_trans(x.header.get_vox2ras_tkr(), vox_coords) / 1000 # in m
    
    # make a montage - mni coordinate frame
    mni_montage = mne.channels.make_dig_montage({c:p for c,p in zip(ch_names, ras_coords)}, coord_frame='mni_tal')
    mni_montage.add_mni_fiducials()
    
    # our coordinates are in MNI_TAL, we must convert them to mri for the transform to work, maybe?
    mri_to_mni = mne.read_talxfm(subject, subjects_dir)
    mni_montage.apply_trans(mne.transforms.Transform(fro='mni_tal', to='mri', trans=np.linalg.inv(mri_to_mni['trans'])))
        
    # at this point, the coordinates are in scanner RAS
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Before Projection', **brain_kwargs)
        
    brain.add_foci(ras_coords, color='blue', scale_factor=0.4)
    img = brain.screenshot()
    brain.close()
    ax[0].imshow(img)
    ax[0].set_title('Before projection')
    ax[0].set_axis_off()
    
    # project onto pial surface
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    ras_coords_mm = ras_coords * 1000
    pial_pos, pial_idx = snap_to_surface(ras_coords_mm, pial_surf[0])
    
    # plot those too    
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir, 
                          views=['lateral', 'medial'], title='After Projection', **brain_kwargs)

    brain.add_foci(pial_pos/1000, color='red', scale_factor=0.4)
    img2 = brain.screenshot()
    brain.close()
    
    ax[1].imshow(img2)
    ax[1].set_title('After projection')
    ax[1].set_axis_off()
    
    # warp to fsaverage
    # load the freesurfer brain maps
    subject_brain = nib.load(f'{subjects_dir}/{subject}/mri/brain.mgz')
    template_brain = nib.load(f'{subjects_dir}/fsaverage/mri/brain.mgz')
        
    plot_overlay(template_brain, subject_brain,
             title=f'{subject}\nAlignment with fsaverage before Affine Registration')
    
    # FOR SPEED, REMOVE AFTER
    zooms = dict(translation=5, rigid=5, affine=5, sdr=5)

    reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
                moving=subject_brain, static=template_brain, zooms=zooms)
    
    subject_brain_sdr = mne.transforms.apply_volume_registration(
                moving=subject_brain, static=template_brain, reg_affine=reg_affine, sdr_morph=sdr_morph)
    
    plot_overlay(template_brain, subject_brain_sdr, title=f'{subject}\nAlignment with fsaverage after Affine Registration')
    
    montage_warped = mne.preprocessing.ieeg.warp_montage(
        montage=mni_montage, moving=subject_brain, static=template_brain,
        reg_affine=reg_affine, sdr_morph=sdr_morph, verbose=True)
    
    # make the volume
    elec_image = mne.preprocessing.ieeg.make_montage_volume(mni_montage,
                                                            subject_brain)
                                                                
    
    
    # add fiducials first?
    montage_warped.add_estimated_fiducials('fsaverage', subjects_dir)
    
    # convert montage_warped to mni...
    fsmri_to_mni = mne.read_talxfm('fsaverage', subjects_dir)
    montage_warped.apply_trans(fsmri_to_mni)
    #montage_warped.add_mni_fiducials()
        
    """
    # since the coordinates are in scanner RAS, we can apply the reg_affine directly
    reg_pos = mne.channels.montage.apply_trans(
        mne.transforms.Transform(fro='ras', to='ras', trans=np.linalg.inv(reg_affine)),
        ras_coords)
        
    # SDR morph
    sdr_pos = sdr_morph.transform_points(reg_pos, coord2world=sdr_morph.domain_grid2world,
                                         world2coord=sdr_morph.domain_world2grid)
    
    # now, back to the voxels for the static image
    vox_pos = mne.transforms.apply_trans(np.linalg.inv(template_brain.header.get_vox2ras()),
                                         sdr_pos)
    
    ras_pos = mne.transforms.apply_trans(template_brain.header.get_vox2ras_tkr(), vox_pos)
    ch_pos = {ch_name: p for ch_name,p in zip(ch_names, ras_pos)}
    
    # create a montage
    montage_warped = mne.channels.make_dig_montage(ch_pos, coord_frame='mri')
    
    # ensure correct alignment to fsaverage?
    #montage_warped.add_estimated_fiducials('fsaverage', subjects_dir)
    # apply fiducial transformation?
    #template_trans = mne.channels.compute_native_head_t(montage_warped)
    #montage_warped.apply_trans(template_trans)
    """
    #%plot the positions
    pos_warped = montage_warped.get_positions()
    pos_warped_only = np.array([loc for ch_name, loc in pos_warped['ch_pos'].items()])
    
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', 'pial', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)
    
    
    fsavbrain.add_foci(pos_warped_only, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=False)
    '''
    if subject == 'sub-09':
        run = '2'

        #continue # this participant is problematic
    elif subject in ['sub-54', 'sub-57']:
        run = '2'
    else:
        run = '1'
        
    bids_path = mne_bids.BIDSPath(root=DATA_PATH, session='iemu', task='film', suffix='ieeg',
                         acquisition='clinical', run=run,
                         datatype=datatype, extension='vhdr')
    bids_path = bids_path.update(subject=subject[-2:])

    # % load the data
    raw = mne_bids.read_raw_bids(bids_path=bids_path, verbose=False)

    tmp_info = raw.info
    tmp_info.set_montage(montage_warped)
    #fsavbrain.add_sensors(tmp_info, trans='fsaverage')
    
    '''
    img3 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[2].imshow(img3)
    ax[2].set_title('Warped to fsaverage')
    ax[2].set_axis_off()
    
    plt.tight_layout()

    mni_montage.plot(kind='3d', show=True)
    montage_warped.plot(kind='3d', show=True)
    
#%% none of this works - let's start with the raw recordings (cell above)
brain_kwargs = dict(cortex='low_contrast', alpha=0.7, background='white', size=(800,1600))

for subject in SUBJECTS[2:4]:
    fig,ax=plt.subplots(ncols=3)
    
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Before Projection', **brain_kwargs)
    
    # 3d positions
    pos = np.array([surface_infos[subject]['dig'][ch_ix]['r'] for ch_ix,_ in enumerate(surface_infos[subject]['ch_names'])]) * 1000
    
   # brain.add_sensors(surface_infos[subject], transes[subject])
    brain.add_foci(pos, color='blue', scale_factor=0.4)
    img = brain.screenshot()
    brain.close()
    ax[0].imshow(img)
    ax[0].set_title('Before projection')
    ax[0].set_axis_off()
    
    # project onto pial surface
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    pial_pos, pial_idx = snap_to_surface(pos, pial_surf[0])
    
    # we can adjust the surface info here
    tmp_surface_info = surface_infos[subject].copy()
    
    # take the dig points and update them with the new positions
    #ch_pos = {ch_name: ch_pos for ch_name,ch_pos in zip(surface_infos[subject]['ch_names'], pos)}
    
    brain = mne.viz.Brain(subject, 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='After Projection', **brain_kwargs)

    brain.add_foci(pial_pos, color='red', scale_factor=0.4)
    img2 = brain.screenshot()
    brain.close()
    
    ax[1].imshow(img2)
    ax[1].set_title('After projection')
    ax[1].set_axis_off()
    
    # warp to fsaverage
    # load the freesurfer brain maps
    subject_brain = nib.load(f'{subjects_dir}/{subject}/mri/brain.mgz')
    template_brain = nib.load(f'{subjects_dir}/fsaverage/mri/brain.mgz')
        
    plot_overlay(template_brain, subject_brain,
             f'{subject}\nAlignment with fsaverage before Affine Registration')
    
    # FOR SPEED, REMOVE AFTER
    zooms = dict(translation=5, rigid=5, affine=5, sdr=5)

    reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
                subject_brain, template_brain, zooms=zooms, verbose=True)
    
    subject_brain_sdr = mne.transforms.apply_volume_registration(
                subject_brain, template_brain, reg_affine, sdr_morph)
    
    plot_overlay(template_brain, subject_brain_sdr, f'{subject}\nAlignment with fsaverage after Affine Registration')
    
    
    # for the warping, the coordinates are moved into scanner RAs
    # reading the code for warp_montage, and the code
    # provided by the authors of the dataset,
    # I believe our coordinates are
    # already in scanner RAs - not in freesurfer RAs
    # so we can go straight to:
    # apply the reg_affine on the coordinates
    reg_pos = mne.channels.montage.apply_trans(
        mne.transforms.Transform(fro='ras', to='ras', trans=np.linalg.inv(reg_affine)),
        pos)
        
    # SDR morph
    sdr_pos = sdr_morph.transform_points(reg_pos, coord2world=sdr_morph.domain_grid2world,
                                         world2coord=sdr_morph.domain_world2grid)
    
    # now, back to the voxels for the static image
    vox_pos = mne.transforms.apply_trans(np.linalg.inv(template_brain.header.get_vox2ras()),
                                         sdr_pos)
    
    ras_pos = mne.transforms.apply_trans(template_brain.header.get_vox2ras_tkr(), vox_pos)
    
    ch_pos = {ch_name: ch_pos for ch_name,ch_pos in zip(surface_infos[subject]['ch_names'], ras_pos)}
    
    # create a montage
    montage_warped = mne.channels.make_dig_montage(ch_pos, coord_frame='mri')
    
    # warp the montage too
    #montage_warped = mne.preprocessing.ieeg.warp_montage(
     #   montage=montage, moving=subject_brain, static=template_brain,
      #  reg_affine=reg_affine, sdr_morph=sdr_morph, verbose=True)

 #   montage_warped.add_estimated_fiducials('fsaverage', subjects_dir)
    
  #  template_trans = mne.channels.compute_native_head_t(montage_warped)
   # montage_warped.apply_trans(template_trans)
    

    #%plot the positions
    pos_warped = montage_warped.get_positions()
    pos_warped_only = np.array([loc for ch_name, loc in pos_warped['ch_pos'].items()])
    
    fsavbrain = mne.viz.Brain('fsaverage', 'lh', subjects_dir=subjects_dir,
                          views=['lateral', 'medial'], title='Warp', **brain_kwargs)
    #fsavbrain.add_sensors()
    fsavbrain.add_foci(pos_warped_only, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=False)
    img3 = fsavbrain.screenshot()
    fsavbrain.close()
    ax[2].imshow(img3)
    ax[2].set_title('Warped to fsaverage')
    ax[2].set_axis_off()
    
    plt.suptitle(subject)
    plt.tight_layout()
    
    # well this does not look good...

    #%%
    """
    # OPTION 1: NATIVE MRI > FREESURFER RAS; does change it but it's worse
    # the coordinates are in native MRI space and must be transformed to freesurfer RAS
    # to be compatible with the fsaverage brain
    # load the original raw native MRI and FreeSurfer's T1.mgz
    native_mri = nib.load(f"{DATA_PATH}/{subject}/ses-mri3t/anat/{subject}_ses-mri3t_run-1_T1w.nii.gz")
    t1_mgz = nib.load(f"{subjects_dir}/{subject}/mri/T1.mgz")

    # etract the affine matrices
    # M_native converts Voxels -> Native Scanner RAS
    M_native = native_mri.affine 
    
    # T_orig converts Voxels -> FreeSurfer Surface RAS (tkr space)
    T_orig = t1_mgz.header.get_vox2ras_tkr() 
    
    # apply the trans to the montage
    vox2ras = mne.transforms.Transform(fro='mri_voxel', to='mri', trans=np.linalg.inv(M_native))
    montage.apply_trans(vox2ras)
    """ 
    
    # OPTION 3
    #head_mri_t = mne.coreg.estimate_head_mri_t(subject, subjects_dir)
    #montage.apply_trans(head_mri_t)
    
    # OPTION 2: TO BE USED WITH OPTION 1 or 3; AFTER MRI_VOXEL > MRI, NOW MRI > MNI
    #mri_to_mni = mne.read_talxfm(subject, subjects_dir)
    #montage.apply_trans(mri_to_mni)
    #montage.apply_trans(mne.transforms.Transform(fro="mni_tal", to="mri", trans=np.eye(4)))    
    
    
    # transform the reg_affine computation to MRI coordinate frame
    #subject_vox2ras_tkr = subject_brain.header.get_vox2ras_tkr()
    #template_vox2ras_tkr = np.linalg.inv(template_brain.header.get_vox2ras_tkr())
    
   # reg_affine_mri = template_vox2ras_tkr @ reg_affine @ subject_vox2ras_tkr
   #  talairach_trans = mne.read_talxfm(subject, subjects_dir=subjects_dir)
    # reg_affine = talairach_trans['trans']
    
    #%%
    # plot the two electrode sets
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    nilearn.plotting.plot_glass_brain(elec_image, axes=axes[0], cmap='Dark2')
    fig.text(0.1, 0.65, 'Subject T1', rotation='vertical')
    nilearn.plotting.plot_glass_brain(warped_elec_image, axes=axes[1],
                                      cmap='Dark2')
    fig.text(0.1, 0.25, 'fsaverage', rotation='vertical')
    fig.suptitle('Electrodes warped to fsaverage')