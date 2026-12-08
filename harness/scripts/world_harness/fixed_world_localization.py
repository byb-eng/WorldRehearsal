"""Localize an incoming image against frozen 3D anchors; never optimize them."""
import cv2
import numpy as np


def localize(xyz, pixels, intrinsic, heldout, *, threshold=4., predicted_depth=None):
    xyz=np.asarray(xyz,np.float64);pixels=np.asarray(pixels,np.float64)
    k=np.asarray(intrinsic,np.float64);heldout=np.asarray(heldout,bool)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or pixels.shape!=(len(xyz),2)
            or heldout.shape!=(len(xyz),) or k.shape!=(3,3)
            or not all(np.isfinite(x).all() for x in (xyz,pixels,k))):
        raise ValueError('Invalid fixed-world image correspondences')
    train=np.flatnonzero(~heldout);test=np.flatnonzero(heldout)
    result=dict(accepted=False,old_geometry_optimized=False,train_count=len(train),heldout_count=len(test))
    if len(train)<12 or len(test)<6:return dict(result,reason='insufficient_anchors')
    cv2.setRNGSeed(0)
    ok,rvec,tvec,inliers=cv2.solvePnPRansac(xyz[train],pixels[train],k,None,
        iterationsCount=1000,reprojectionError=threshold,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<12:return dict(result,reason='insufficient_pnp_consensus')
    fit=train[inliers[:,0]]
    rvec,tvec=cv2.solvePnPRefineLM(xyz[fit],pixels[fit],k,None,rvec,tvec)
    projected=cv2.projectPoints(xyz,rvec,tvec,k,None)[0][:,0]
    rotation=cv2.Rodrigues(rvec)[0]
    camera_depth=(xyz@rotation.T+tvec.ravel())[:,2]
    residual=np.linalg.norm(projected-pixels,axis=1)
    supported=(residual<=threshold)&(camera_depth>0)
    w2c=np.eye(4);w2c[:3,:3]=rotation;w2c[:3,3]=tvec.ravel()
    result.update(observed_camera=np.linalg.inv(w2c).tolist(),
        train_supported_fraction=float(supported[train].mean()),
        heldout_supported_fraction=float(supported[test].mean()),
        heldout_median_pixels=float(np.median(residual[test])),
        heldout_p95_pixels=float(np.percentile(residual[test],95)),
        reprojection_threshold=threshold,reason='fixed_world_pnp_with_heldout_pixels')
    result['accepted']=bool(supported[train].mean()>=.6 and supported[test].mean()>=.6)
    if predicted_depth is not None:
        depth=np.asarray(predicted_depth,float)
        if depth.shape!=(len(xyz),) or not np.isfinite(depth).all() or np.any(depth<=0):
            raise ValueError('Invalid predicted anchor depth')
        # Fit scale only on training reprojection inliers. No per-frame median
        # normalization: each scale is measured against the same frozen world.
        scale=float(np.median(camera_depth[fit]/depth[fit]))
        relative=np.abs(scale*depth-camera_depth)/np.maximum(camera_depth,1e-8)
        result.update(depth_scale=scale,heldout_depth_median_relative=float(np.median(relative[test])),
            heldout_depth_supported_fraction=float(np.mean(relative[test]<=.05)),
            depth_accepted=bool(scale>0 and np.mean(relative[test]<=.05)>=.6))
        result['accepted'] &= result['depth_accepted']
    return result,dict(residual=residual,supported=supported,camera_depth=camera_depth)
