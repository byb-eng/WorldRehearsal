"""Separate native observed anchors from editable unseen-scene completion."""
import numpy as np

POLICY = 'observed_forward_unseen_turn_completion_v1'

INITIAL_ANCHOR_INSTRUCTIONS = '''
Plan the reference BEFORE constructing the initial scene, using the original
photograph AND the complete commanded route. For navigation, select a SMALL set
of distant, major stationary landmarks that remain useful after nearby objects
leave view. Do not equate a large foreground mask with a useful route landmark.
Preserve necessary observed foreground/task objects, but do not add nearby wall
panels, window bars, chair copies, fine fixtures or overlapping fragments merely
to fill the frame. Prefer a few distinct distant buildings, trunks, lamps or
scene boundaries with clear spatial roles; usually 2-3 route landmarks suffice.
For a forward route, use objects actually visible in the original far view,
preserving their image locations and relative layout. Check whether predicted
depth collapses near/far separation or the route passes every depth; report that
construction issue rather than inventing repeated roadside objects. For turns
revealing unknown space, a small amount of plausible DISTANT coarse scene
completion is allowed, planned once at initialization. Keep the street/facade
axis reasonable; do not surround the camera with near walls or dense props.
Unknown additions are hypotheses, separate from observed objects and memory.
This is a coarse position/layout reference, not detailed facade reconstruction.
'''


def initial_anchor_context(config=None, depth=None):
    """Give first-pass perception/selection route and relative-depth evidence."""
    result = dict(policy='initial_sparse_distant_anchors_v1',
        stage='before_initial_scene_construction',
        navigation_anchor_budget=3,prefer='few major distant fixed landmarks',
        preserve_required_foreground_objects=True,
        forbidden_additions=['nearby filler wall','dense facade stiles','copied furniture','redundant object fragments'])
    segments=(config or {}).get('segments',[])
    arrays=[np.asarray(s['cameras'],float) for s in segments if s.get('cameras') is not None]
    if arrays:
        cameras=np.concatenate(arrays)
        result.update(route=route_evidence_policy(cameras),
            camera_samples=cameras[np.linspace(0,len(cameras)-1,min(17,len(cameras)),dtype=int)].tolist(),
            camera_position_bounds=[cameras[:,:3,3].min(0).tolist(),cameras[:,:3,3].max(0).tolist()],
            commanded_tasks=[s.get('instruction','') for s in segments])
    if depth is not None:
        finite=np.asarray(depth,float);finite=finite[np.isfinite(finite)&(finite>0)]
        if len(finite):
            normalized=finite*3/float(np.median(finite))
            result['normalized_depth_quantiles']=np.quantile(normalized,[0,.5,.9,.99,1]).tolist()
            result['depth_units']='same relative median=3 convention as scene builder; not calibrated meters'
    return result


def route_evidence_policy(cameras):
    cameras = np.asarray(cameras, dtype=float)
    if cameras.ndim != 3 or cameras.shape[1:] != (4,4) or not len(cameras) or not np.isfinite(cameras).all():
        raise ValueError('A finite camera trajectory is required')
    initial = cameras[0]
    rotations = np.einsum('ij,njk->nik', initial[:3,:3].T, cameras[:,:3,:3])
    angles = np.degrees(np.arccos(np.clip((np.trace(rotations,axis1=1,axis2=2)-1)/2,-1,1)))
    positions = (cameras[:,:3,3]-initial[:3,3])@initial[:3,:3]
    straight_forward = (float(angles.max()) < .1 and
        float(np.linalg.norm(positions[:,:2],axis=1).max()) < 1e-5 and
        bool(np.all(np.diff(positions[:,2]) >= -1e-6)))
    return dict(policy=POLICY,
        mode='observed_only_forward' if straight_forward else 'observed_plus_scene_completion',
        max_rotation_degrees=float(angles.max()),
        allow_hypothetical_copies=not straight_forward,
        observed_rule='Use actual source masks and cached depth at native positions; preserve their relative layout and orientation.',
        unknown_rule=('Restore distant visible landmarks; do not replace them with invented repeated roadside objects.'
            if straight_forward else
            'Permit scene-related fixed completion in newly revealed unknown space. Preserve observed content; align walls with the street/facade and keep the route clear. Unknown additions are hypotheses, not observed memory.'),
        depth_rule='Check trajectory/depth scale and occlusion. Missing coverage cannot authorize moving an observed object.',
        continuity_rule='One fixed scene layout over the whole episode, including returns; never spawn objects per segment or attach them to the camera.')
