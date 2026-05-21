# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 10:26:19 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
import dipy
import mne
import nilearn
import mne_bids
from scipy.spatial import cKDTree

from ieegTRFs.config import *
import matplotlib.pyplot as plt


#%%  helper functions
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

def assign_hemisphere(elec_coords_mm):
    """
    Return a boolean mask: True → left hemisphere, False → right hemisphere.
    """
    # elec_coords_mm is (N,3) in native mm
    x = elec_coords_mm[:, 0]
    return x < 0

def cartesian_to_spherical(xyz):
    """
    Returns theta (inclination, 0 at north pole) and phi (azimuth)
    in radians for each point.
    """
    x, y, z = xyz.T
    r = np.linalg.norm(xyz, axis=1)
    # avoid division by zero
    r[r == 0] = 1e-12
    theta = np.arccos(z / r)          # [0, pi]
    phi   = np.arctan2(y, x)          # [-pi, pi]
    return np.column_stack([theta, phi])

# %% load the surface info and trans
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}

#%%
pial_fsav = nib.freesurfer.read_geometry(f'{subjects_dir}/fsaverage/surf/lh.pial')
sphr_fsav_ = nib.freesurfer.read_geometry(f'{subjects_dir}/fsaverage/surf/lh.sphere')

# settings
method = 'morph'  # options: 'spheres', 'weighted-spheres', 'morph' 

if method == 'morph':
    transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
    source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-pial-src.fif', verbose=False) for subject in SUBJECTS}

    # create a source space for fsaverage (this takes a while)
    if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
        src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')
    else:

        src_to = mne.setup_source_space('fsaverage', 
                                        subjects_dir=subjects_dir)
        src_to.save(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

     # compute source maps for all subjects
    morphs = {
         subject: mne.compute_source_morph(
             src=source_spaces[subject],
             subject_from=subject,
             subject_to='fsaverage',
             src_to=src_to,
             subjects_dir=subjects_dir,
             verbose=False
         )
         for subject in SUBJECTS
     }

#%% CUT FROM VIZ-MAIN-ELECTRODES ###
#####################################
# NEEDS ADJUSTMENT ##################
#####################################

# individual electrode locations
for sub_idx, subject in enumerate(SUBJECTS):
        
    # load electrode positions
    method = 'spheres'
    electrodes = pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-snap-electrode-coordinates-{method}.csv')   
    coords = electrodes[['x', 'y', 'z']]
    
    #ecog_chs = [ch for ch in surface_infos[subject]['chs']] # if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    #coords = np.array([ch['loc'][:3] for ch in ecog_chs]) * 1000
    
    # apply identity trans
    

    # visualize it for each participant
    brain = mne.viz.Brain(
        subject,
        "lh",
        "pial",
        subjects_dir=subjects_dir,
        cortex="classic",
        alpha=0.6,
        background="white",
        views=['lateral', 'medial'],
        size=(800, 1600),
        title=subject,
        silhouette=True
    )
    brain.add_foci(coords, hemi='lh', color='blue', scale_factor=0.3)
    brain.show_view(row=1,elevation=130)
    img = brain.screenshot()
    brain.close()

    fig,ax=plt.subplots(figsize=(6,8))
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f'{subject}',fontsize='xx-large')
    plt.tight_layout()
#    fig.savefig(f'C:/users/slaats/Documents/project2-ieeg-gamma/electrode-positions/{subject}-electrodes-snapped-{method}.jpg')
   # fig.savefig(f'{FIG_PATH}/{subject}/{subject}-electrodes-{method}.svg')


# %% mapping using the source spaces instead of the pial surfaces
for subject in SUBJECTS:
    
    source_space = source_spaces[subject]
    morph = morphs[subject]
    n_to, n_from = morph.morph_mat.shape
    
    # electrode coordinates
    ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    pos = np.array([ch['loc'][:3] for ch in ecog_chs]) * 1000
    
    # used vertices
    loc_lh = source_spaces[subject][0]['rr'][np.where(source_spaces[subject][0]['inuse'])] * 1000
    loc_rh = source_spaces[subject][1]['rr'][np.where(source_spaces[subject][1]['inuse'])] * 1000
    

    
 #   verts_from = np.concatenate(morphs[subject].vertices_from)
    src_coords = np.vstack([loc_lh, loc_rh])
        
    # snap the electrodes to the source space
    snapped_pos, snapped_idx = snap_to_surface(pos, src_coords)
    
    # snap electrodes to the pial surface directly
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    pial_pos, pial_idx = snap_to_surface(pos, pial_surf[0])
    
    # then get the indices of the source pos
    pial_to_source_pos, pial_to_source_idx = snap_to_surface(pial_pos, src_coords)
    
    fig,ax=plt.subplots(ncols=3,nrows=2, figsize=(8,8))
    for i,(name,source_points, source_ix) in enumerate(zip(['snap to pial','snap to source', 'snap to pial\nsnap to source'],
                                  [pial_pos, snapped_pos, pial_to_source_pos],
                                  [pial_idx, snapped_idx, pial_to_source_idx])):
        
        native_brain = mne.viz.Brain(
            subject,
            'lh',
            'pial',
            subjects_dir=subjects_dir,
            cortex="classic",
            alpha=0.6,
            background="white",
            views=['lateral', 'medial'],
            size=(800, 1600),
            title=f'{subject} native',
            silhouette=True
        )
    
        native_brain.add_foci(source_points, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=False)
        native_brain.show_view(row=1,elevation=130)
        img = native_brain.screenshot()
        native_brain.close()
        ax[0,i].imshow(img)
        ax[0,i].set_axis_off()
        ax[0,i].set_title(f'native\n({name})')
        
        # now for each of those, map to fsaverage
        fsav_verts = []
        
        if name == 'snap to pial': 
            # impossible currently
            ax[1,i].text(0.5, 0.5, 'no\nmapping', ha='center')
            ax[1,i].set_axis_off()
            continue
        
        else:
            
            brain = brain = mne.viz.Brain(
                'fsaverage',
                'lh',
                'pial',
                subjects_dir=subjects_dir,
                cortex="classic",
                alpha=0.6,
                background="white",
                views=['lateral', 'medial'],
                size=(800, 1600),
                title=f'{subject} fsav',
                silhouette=True
            )
            
            # used vertices
            vert_lh = source_space[0]['vertno']
            vert_rh = source_space[1]['vertno']
            
            for ch_name, ix, pos in zip(surface_infos[subject]['ch_names'],
                                        source_ix, source_points):
                
                # build a sparse indicator vector with 1 at each chosen vertex
                src_vec = np.zeros(src_coords.shape[0])
                src_vec[ix] = 1.0
                
                # convert to source-estimate
                stc = mne.SourceEstimate(data=np.expand_dims(src_vec,axis=1), 
                                         vertices=[vert_lh, vert_rh],
                                         subject=subject,
                                         tmin=0.0, tstep=0.0)
                
                # apply the morph map
                fsav_stc = morph.apply(stc_from=stc)
                
               # fsav_stc.plot(subject='fsaverage',
                #              hemi='lh',
                 #             subjects_dir=subjects_dir,
                  #            surface='pial',         
                   #           time_viewer=False)
                
                # morph this one to fsaverage
             #   fsav_vec = morphs[subject].morph_mat.dot(src_vec)
                
                # get the highest values
                fsav_idx = np.argmax(fsav_stc._data)
                
                # get the vertex id for this one 
                # (should be on the left side; will throw error otherwise)
                
                if fsav_idx > len(src_vec)/2:
                    hemi = 1
                    fsav_idx -= int(len(src_vec)/2)
                else:
                    hemi = 0
                    
                vertex_hemi = fsav_stc.vertices[hemi][fsav_idx]
                
                # convert back into hemisphere + vertex id
              #  cum = np.cumsum([0] + [len(v) for v in morph.vertices_to])
               # hemi = np.searchsorted(cum, fsav_idx, side='right') - 1
               # offset = fsav_idx - cum[hemi]
                
              #  vertex_hemi = morphs[subject].vertices_to[hemi][offset]
                brain.add_foci(vertex_hemi, hemi='lh', color='blue', scale_factor=0.4, coords_as_verts=True)
                
                fsav_verts.append([ch_name, vertex_hemi])
            
            img2 = brain.screenshot()
            brain.close()
            ax[1,i].imshow(img2)
            ax[1,i].set_axis_off()
            ax[1,i].set_title(f'fsaverage\n({name})')
                
            fsav_verts = pd.DataFrame(fsav_verts, columns=['ch_name','vert'])        
        
    plt.suptitle(subject)
    plt.tight_layout()
        
        #%%
    fsav_verts = []
    
    # find vertices per hemisphere
    for ch_name, ix, pos, pial in zip(surface_infos[subject]['ch_names'], snapped_idx, snapped_pos, pial_pos):
        
        # build a sparse indicator vector with 1 at each chosen vertex
        src_vec = np.zeros(src_coords.shape[0])

        
        # morph this one to fsaverage
        fsav_vec = morphs[subject].morph_mat.dot(src_vec)
        
        # get the indices of '1'
        fsav_idx = np.argmax(fsav_vec)
        
        # convert back into hemisphere + vertex id
        cum = np.cumsum([0] + [len(v) for v in morphs[subject].vertices_to])
        hemi = np.searchsorted(cum, fsav_idx, side='right') - 1
        offset = fsav_idx - cum[hemi]
        
        vertex_hemi = morphs[subject].vertices_to[hemi][offset]
        brain.add_foci(vertex_hemi, hemi='lh', color='blue', scale_factor=0.3, coords_as_verts=True)
        
        fsav_verts.append([ch_name, vertex_hemi])

    fsav_verts = pd.DataFrame(fsav_verts, columns=['ch_name','vert'])        
 #   fsav_verts.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-{method}.csv')
 
        
    brain.show_view(row=1,elevation=130)
    img = brain.screenshot()
    brain.close()
    
    native_brain.show_view(row=1,elevation=130)
    native_img = native_brain.screenshot()
    native_brain.close()
    
    native_brain_pial.show_view(row=1,elevation=130)
    native_img_pial = native_brain_pial.screenshot()
    native_brain_pial.close()
    
    
    ax[0].imshow(native_img_pial)
    ax[0].set_axis_off()
    ax[0].set_title('native\n(snap to pial)')
    
    ax[1].imshow(native_img)
    ax[1].set_axis_off()
    ax[1].set_title('native\n(snap to source space)')
    
    ax[2].imshow(fsav_img)
    ax[2].set_axis_off()
    ax[2].set_title('fsaverage\n(source to source)')
    
    
    ax[2].imshow(img)
    ax[2].set_axis_off()
    ax[2].set_title('fsaverage\n(source to source)')
    plt.suptitle(subject)
    plt.tight_layout()
  #  fig.savefig(f'{FIG_PATH}/{subject}/{subject}-fsav-electrodes-{method}.svg')
      
    
    
# %% mapping
# spherical representation of fsaverage spherical surface
sphr_fsav = cartesian_to_spherical(sphr_fsav_[0])

# loop over subjects
for sub_idx, subject in enumerate(SUBJECTS):
   
    # load surfaces
    pial_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.pial')
    sphr_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/lh.sphere')

    # load electrode coordinates
    ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    pos = np.array([ch['loc'][:3] for ch in ecog_chs]) * 1000
    
    #electrodes = pd.read_csv(f'{DATA_PATH}/{subject}/ses-iemu/ieeg/{subject}_ses-iemu_acq-clinical_electrodes.tsv', sep='\t', header=0, index_col=None)   
    #coords_ = electrodes[['x', 'y', 'z']].values
    
    # filter out the right hemisphere electrodes
    coords = pos[assign_hemisphere(pos)]
    
    # snap contacts to subject pial surface
    snapped_pts, snapped_idx = snap_to_surface(coords, pial_surf[0])
        
    #### map snapped points to fsaverage space
    if method == 'spheres':
        # cartesian to spherical coordinates
        sphr_subj = cartesian_to_spherical(sphr_surf[0])
    
        # KDTree of fsaverage sphere
        fsav_tree = cKDTree(sphr_fsav)
        
        # find closest fsaverage vertex for each subject vertex
        dist, fsav_idx = fsav_tree.query(sphr_subj, k=1)
        
        # find the vertices of the channels on fsavg
        fsav_coord_idx = fsav_idx[snapped_idx]
        
        # now we get the coordinates of these vertices
        fsaverage_pts = pial_fsav[0][fsav_coord_idx]
        
        # save the coordinates
        snapdf = pd.DataFrame(snapped_pts, columns=['x', 'y', 'z'])
        snapdf['ch_name'] = np.squeeze(np.array(surface_infos[subject]['ch_names'])[assign_hemisphere(pos)])
        snapdf.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-snap-electrode-coordinates-{method}.csv')
        
        fsavdf = pd.DataFrame(fsaverage_pts, columns=['x', 'y', 'z'])
        fsavdf['ch_name'] = np.squeeze(np.array(surface_infos[subject]['ch_names'])[assign_hemisphere(pos)])
        fsavdf.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-coordinates-{method}.csv')
        
    elif method == 'weighted-spheres':
        # cartesian to spherical coordinates
        sphr_subj = cartesian_to_spherical(sphr_surf[0])
    
        # KDTree of fsaverage sphere
        fsav_tree = cKDTree(sphr_fsav)
        
        # find closest fsaverage vertex for each subject vertex
        dist, fsav_idx = fsav_tree.query(sphr_subj, k=1)
        
        # re calculate the snapping as well
        k = 5
        eps = 1e-12
        
        fsaverage_pts = np.empty_like(coords)
        weighted_pts = np.empty_like(coords)
        
        for coord_idx, coord in enumerate(coords):
            
            sub_tree = cKDTree(pial_surf[0])
            wsnap_dists, wsnap_idx = sub_tree.query(coord, k=k)
            
            # weights for distances
            w = 1.0 / (wsnap_dists + eps)
            w /= w.sum() # normalisation
            
            # map to fsaverage 
            fsav_coord_idx = fsav_idx[wsnap_idx]
            
            # take the weighted average
            fsaverage_pts[coord_idx] = np.dot(w, pial_fsav[0][fsav_coord_idx])
            
            # weighted inidividual
            weighted_pts[coord_idx] = np.dot(w, pial_surf[0][wsnap_idx])
            
        snapped_pts = weighted_pts.copy()
        
        # save the coordinates
        snapdf = pd.DataFrame(snapped_pts, columns=['x', 'y', 'z'])
        snapdf['ch_name'] = np.squeeze(np.array(electrodes['name'][assign_hemisphere(coords_)]))
        snapdf.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-snap-electrode-coordinates-{method}.csv')
        
        fsavdf = pd.DataFrame(fsaverage_pts, columns=['x', 'y', 'z'])
        fsavdf['ch_name'] = np.squeeze(np.array(electrodes['name'][assign_hemisphere(coords_)]))
        fsavdf.to_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-coordinates-{method}.csv')
                    
    elif method == 'morph':
        raise NotImplementedError()
        """
        rh_surf = nib.freesurfer.read_geometry(f'{subjects_dir}/{subject}/surf/rh.pial')
        
        n_verts = pial_surf[0].shape[0]
        n_verts_rh = rh_surf[0].shape[0]
        stc_data = np.zeros((n_verts, 1))          # (V_subj, 1 time point)
        rh_data = np.zeros((n_verts_rh, 1))
        stc_data[snapped_idx, 0] = 1.0        # mark electrode vertices
        stc_data = np.vstack([stc_data,rh_data])
        stc = mne.SourceEstimate(
            data=stc_data,
            vertices=[np.arange(n_verts), np.arange(n_verts_rh)],        # list with one array per hemi
            tmin=0.0,
            tstep=1.0,
            subject=subject,
            verbose=False
        )

        # morph the dummy data to fsaverage
        fsav_dummy = morphs[subject].apply(stc)
        
        # extract the coordinates of the locations that are not zero
        fsaverage_coords = pial_fsav[0][fsav_dummy > 0 ]
        """

# %% trying to use the morph from pial to pial     

# for subject in SUBJECTS:
subject = 'sub-03'    
src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

for subject in SUBJECTS: 
    
    src = mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-pial-src.fif')
    
    morph = mne.compute_source_morph(src=src, 
                                     subject_from=subject, 
                                     subject_to='fsaverage',
                                     subjects_dir=subjects_dir,
                                     src_to=src_to)
    # get the vertices for the electrodes
    ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    pos = np.array([ch['loc'][:3] for ch in ecog_chs])
    
    # filter out the right hemisphere electrodes
    coords = pos[assign_hemisphere(pos)]
    
    lh_locs = src[0]['rr'][np.where(src[0]['inuse'])[0]]
    rh_locs = src[1]['rr'][np.where(src[1]['inuse'])[0]]
    
    # snap contacts to subject pial surface
    snapped_pts, snapped_idx = snap_to_surface(coords, lh_locs)
    
    # use morph.apply - we create a source estimate first
    data_rh = np.zeros((rh_locs.shape[0], 1))
    data_lh = np.zeros((lh_locs.shape[0], 1))
    data_lh[snapped_idx,0] = 1.0
    
    dt = np.vstack([data_lh, data_rh])
    verts = [np.arange(lh_locs.shape[0]), 
              np.arange(rh_locs.shape[0])]
    
    stc = mne.SourceEstimate(data=dt, 
                             vertices=verts,
                             subject=subject,
                             tmin=0.0, tstep=0.0)
    
    
    stc.plot(subject=subject,
        hemi='lh',
        subjects_dir=subjects_dir,
        surface='pial',         
        time_viewer=False)
    
    fsav_stc = morph.apply(stc_from=stc)
    
    fsav_stc.plot(subject='fsaverage',
                  src_to=src_to,
                  hemi='lh',
                  subjects_dir=subjects_dir,
                  surface='pial',         
                  time_viewer=False)
    

