"""Fit only incoming geometry to a frozen world with a positive Sim(3).

Residuals test registration consistency, not geometric truth. Held-out points
must not be used to choose a transform. Generated views remain hypotheses.
"""
import numpy as np


def similarity(source, target):
    x=np.asarray(source,float);y=np.asarray(target,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or len(x)<3:
        raise ValueError('Need matching Nx3 coordinates')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite anchors')
    a=x-x.mean(0);b=y-y.mean(0)
    if np.linalg.matrix_rank(a,tol=1e-8)<2 or np.linalg.matrix_rank(b,tol=1e-8)<2:
        raise ValueError('Collinear or coincident anchors cannot constrain registration')
    u,s,vt=np.linalg.svd(b.T@a/len(a));sign=np.ones(3);sign[-1]=np.linalg.det(u@vt)
    rotation=u@np.diag(sign)@vt
    scale=float((s*sign).sum()/np.mean(np.sum(a*a,axis=1)))
    if scale<=0 or not np.isfinite(scale):raise ValueError('Invalid scale')
    translation=y.mean(0)-scale*rotation@x.mean(0)
    result=np.eye(4);result[:3,:3]=scale*rotation;result[:3,3]=translation
    return result


def transform(points, matrix):
    return np.asarray(points)@matrix[:3,:3].T+matrix[:3,3]


def register(source,target,heldout,*,threshold,iterations=128,seed=0):
    x=np.asarray(source,float);y=np.asarray(target,float);heldout=np.asarray(heldout,bool)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or heldout.shape!=(len(x),):
        raise ValueError('Invalid correspondence arrays')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(threshold) or threshold<=0:
        raise ValueError('Invalid coordinates or residual threshold')
    train=np.flatnonzero(~heldout);test=np.flatnonzero(heldout)
    if len(train)<12 or len(test)<6:raise ValueError('Need fitting and held-out anchors')
    rng=np.random.default_rng(seed);best=None;best_count=0
    for _ in range(iterations):
        sample=rng.choice(train,3,replace=False)
        try:matrix=similarity(x[sample],y[sample])
        except ValueError:continue
        inliers=train[np.linalg.norm(transform(x[train],matrix)-y[train],axis=1)<=threshold]
        if len(inliers)>best_count:best=inliers;best_count=len(inliers)
    if best is None or len(best)<12:return dict(accepted=False,reason='insufficient_consensus')
    matrix=similarity(x[best],y[best])
    residual=np.linalg.norm(transform(x,matrix)-y,axis=1)
    fit=float(np.mean(residual[train]<=threshold));validation=float(np.mean(residual[test]<=threshold))
    return dict(accepted=fit>=.6 and validation>=.6,
        local_to_world=matrix.tolist(),scale=float(np.cbrt(np.linalg.det(matrix[:3,:3]))),
        train_count=len(train),heldout_count=len(test),train_supported_fraction=fit,
        heldout_supported_fraction=validation,heldout_median=float(np.median(residual[test])),
        heldout_p95=float(np.percentile(residual[test],95)),threshold=threshold,
        reason='geometric_consistency_only',old_geometry_optimized=False,
        physical_truth_verified=False)
