"""Opt-in reference-render priors. Never reinterpret these proxies as measured depth.

Terrain is a fixed world similarity, shared by all qualified terrain supports.
Atmosphere is an angular background: translation-free but rotation-sensitive.
No scene-specific IDs, label classifier, inference call, or global patch on import.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np

POLICY='far_background_fixed_terrain_directional_atmosphere_v1'
AGENT_RULES='''For each observed mask, choose local, distant_terrain, or atmosphere.
Use the actual image, mask, full task and existing memory. Distant terrain means
mountain scenery beyond the local navigable scene; a nearby rock, hill being
approached, mountain painting, and mixed foreground/background mask are local
or uncertain, not distant terrain. Atmosphere means actual sky/cloud background,
not smoke/fog surrounding the observer, reflections, pictures or flying subjects.
Do not relabel to hide poor geometry. Cite evidence and abstain when uncertain.
Keep object/patch IDs: a shared render rule does not merge physical entities.
An approved distant prior is a rendering assumption, not metric depth. Keep the
initial anchor, D, and recipe fixed across frames/segments; new observations must
be associated before inheriting an old recipe. Do not move buildings with camera
translation. Atmospheric angular position follows camera rotation, not framing.
'''

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def validate_anchor(anchor):
    a=np.asarray(anchor,float)
    if (a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1])
        or not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-7)
        or not np.isclose(np.linalg.det(a[:3,:3]),1)):
        raise ValueError('A fixed rigid observation anchor is required')
    return a

def transform_points(points,anchor,factor):
    anchor=validate_anchor(anchor)
    if not np.isfinite(factor) or factor<1:raise ValueError('Far prior cannot pull geometry nearer')
    return anchor[:3,3]+factor*(np.asarray(points,float)-anchor[:3,3])

def render_points(proxy,role,anchor,pose):
    if role=='atmosphere':
        # Directional sky only. This is not persistent moving world geometry.
        return np.asarray(proxy)+(np.asarray(pose)[:3,3]-np.asarray(anchor)[:3,3])
    return np.asarray(proxy)

def compile_plan(world,decisions,D,anchor,terrain_multiple=20.,sky_multiple=1000.):
    anchor=validate_anchor(anchor)
    if not np.isfinite(D) or D<=0:raise ValueError('Initial D must be positive and frozen')
    if not (1<terrain_multiple<sky_multiple):raise ValueError('Invalid prior ordering')
    if set(decisions)!=set(world['objects']):raise ValueError('Decide every object exactly once')
    bindings={};min_depth={'distant_terrain':float('inf'),'atmosphere':float('inf')}
    for oid,obj in world['objects'].items():
        row=decisions[oid];role=row['role']
        if role not in ['local','distant_terrain','atmosphere']:raise ValueError('Unknown role')
        if role=='local':continue
        if row.get('qualified') is not True or not row.get('evidence'):
            raise ValueError('Nonlocal prior requires explicit semantic qualification')
        if 'far_background_recipe' in obj or 'reference_render_geometry' in obj or 'distant_layer' in obj:
            raise ValueError('Use original support; never repeatedly displace a proxy')
        path=Path(world['source'])/obj['geometry']['path']
        if sha(path)!=obj['geometry']['sha256']:raise ValueError('Source geometry hash mismatch')
        with np.load(path) as z:
            ids=np.unique(z['faces']);pts=z['xyz'][ids]
        tr=np.asarray(obj['transform']);pts=pts@tr[:3,:3].T+tr[:3,3]
        depth=((pts-anchor[:3,3])@anchor[:3,:3])[:,2]
        if not len(depth) or not np.isfinite(depth).all() or np.min(depth)<=0:
            raise ValueError('Far support must be visible in its observation anchor')
        min_depth[role]=min(min_depth[role],float(np.min(depth)))
        bindings[oid]=dict(role=role,source=str(path),sha256=sha(path),
            transform=obj['transform'],min_anchor_depth=float(np.min(depth)),decision=deepcopy(row))
    factors={role:max(1.,multiple*D/min_depth[role]) if np.isfinite(min_depth[role]) else 1.
             for role,multiple in [('distant_terrain',terrain_multiple),('atmosphere',sky_multiple)]}
    return dict(policy=POLICY,world_fingerprint=fingerprint(world),D=float(D),anchor=anchor.tolist(),
        terrain_multiple=terrain_multiple,sky_multiple=sky_multiple,factors=factors,bindings=bindings,
        semantic_decisions=decisions,metric_depth_claimed=False,max_translation_from_anchor=.1*terrain_multiple*D,
        scope='Initial support only; changing or new support requires reassociation and a new explicit revision')

def materialize(world,plan,cache):
    if plan['policy']!=POLICY or fingerprint(world)!=plan['world_fingerprint']:
        raise ValueError('Plan/world binding changed; re-associate before rendering')
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);out=deepcopy(world);receipts=[]
    for oid,b in plan['bindings'].items():
        if sha(b['source'])!=b['sha256']:raise ValueError('Source support changed')
        with np.load(b['source']) as z:data={k:z[k].copy() for k in z.files}
        tr=np.asarray(b['transform']);old=data['xyz']@tr[:3,:3].T+tr[:3,3]
        new=transform_points(old,plan['anchor'],plan['factors'][b['role']])
        data['xyz']=(new-tr[:3,3])@np.linalg.inv(tr[:3,:3]).T
        key=fingerprint(dict(binding=b,plan=plan,code_sha256=sha(__file__)))
        path=cache/(key+'.npz')
        if path.exists():
            with np.load(path) as saved:
                if set(saved.files)!=set(data) or any(not np.array_equal(saved[k],v) for k,v in data.items()):
                    raise ValueError('Proxy cache contents changed')
        else:np.savez_compressed(path,**data)
        out['objects'][oid]['geometry']=dict(out['objects'][oid]['geometry'],path=str(path.resolve()),sha256=sha(path))
        out['objects'][oid]['far_background_recipe']=dict(role=b['role'],plan=fingerprint(plan))
        receipts.append(dict(object=oid,source_sha256=b['sha256'],proxy_sha256=sha(path),
            factor=plan['factors'][b['role']],role=b['role'],attributes_preserved=True))
    return out,receipts

def check_camera(plan,pose):
    distance=float(np.linalg.norm(np.asarray(pose)[:3,3]-np.asarray(plan['anchor'])[:3,3]))
    if distance>plan['max_translation_from_anchor']:
        raise ValueError('Camera left prior validity region; require new evidence, not automatic rescaling')
