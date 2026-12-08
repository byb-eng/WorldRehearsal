"""Evidence-bound frame attachments and articulated observed surfaces.

No object names or case IDs are used to infer roles. The agent supplies reviewed
object IDs, parents and joints; unsupported/uncertain assignments fail closed.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from world_harness.core import sha
from world_harness.static_structure import surface_layers

ROLES=('world_static','camera_attached','actor_rigid','actor_joint','reflection','uncertain')

def schema():
    item=dict(type='object',properties={
        'object_id':dict(type='string'), 'role':dict(type='string',enum=list(ROLES)),
        'parent_id':dict(type='string'), 'evidence':dict(type='string',minLength=1),
        'pivot_uv':dict(type='array',items=dict(type='number',minimum=0,maximum=1),minItems=2,maxItems=2),
        'axis':dict(type='string',enum=['none','x','y','z']),
        'amplitude_degrees':dict(type='number',minimum=0,maximum=60),
        'cycles_per_second':dict(type='number',minimum=0,maximum=2),
        'phase_degrees':dict(type='number',minimum=-180,maximum=180),
        'confidence':dict(type='string',enum=['supported','uncertain'])},
        required=['object_id','role','parent_id','evidence','pivot_uv','axis','amplitude_degrees','cycles_per_second','phase_degrees','confidence'],additionalProperties=False)
    return dict(type='array',items=item)

INSTRUCTIONS='''Assign one motion role to EVERY observed object ID, using the current RGB and task.
Separate physical objects from mirror/water reflections; a reflection is an appearance observation, not another physical actor.
Camera-attached objects (worn equipment, visible first-person body parts) move with the viewpoint; do not put them into the stationary world. Distinguish worn equipment from hand-held objects. For navigation-only tasks, a visibly held foreground implement with no commanded independent action may share the visible hand's approximate camera attachment; this is a coarse tracking representation, not a claim of physical rigidity. Preserve small natural sway in the generation prompt. When the task explicitly manipulates/releases an object, do not camera-lock that interaction; defer its detailed action to the video model. Mark uncertain only when the visible ownership or task relation is genuinely unsupported.
For moving articulated subjects, separate actor_rigid body from actor_joint moving parts. A rowing craft cannot be declared articulated merely by translating its boat, rower and oars as one rigid mesh. Reflections cannot become additional oars.
For actor_joint provide an observed parent object ID, joint pivot in normalized opening-image coordinates, an axis in initial-world coordinates, plausible motion amplitude/frequency/phase, and visible evidence. These are coarse control hypotheses, NOT measured joint dynamics. If a joint or required part is unsupported, mark uncertain and ready=false, explaining the missing capability. Do not invent geometry or masks.
For camera_attached use parent_id=camera. For actor_joint its parent must be actor_rigid. Reflections should identify their physical source where supported. Non-joint roles use axis=none and zero amplitude/frequency/phase. Every role must cite image/task evidence. Unknown anatomy/relations must not be silently treated as working rigid proxies.
Static scene geometry is world_static. Reflection and uncertain geometry are retained as evidence, not inserted as independent 3D physical surfaces. This is not permission to erase observed scene coverage: report missing support. Roles govern rendering and world-update eligibility, not appearance memory deletion.
'''

def validate(roles, objects, perspective, ready):
    ids=[r['object_id'] for r in roles]
    if len(ids)!=len(set(ids)) or set(ids)!=set(objects):raise ValueError('Roles must cover observed objects exactly once')
    by={r['object_id']:r for r in roles}
    for r in roles:
        role=r['role'];parent=r['parent_id']
        if ready and (role=='uncertain' or r['confidence']=='uncertain'):
            raise ValueError('Uncertain role requires ready=false and a repair request')
        if role=='camera_attached' and (perspective!='first_person' or parent!='camera'):
            raise ValueError('Camera attachment requires first-person camera parent')
        if role=='actor_joint':
            if parent not in by or by[parent]['role']!='actor_rigid':raise ValueError('Joint needs a rigid actor parent')
            if r['axis']=='none' or r['amplitude_degrees']<=0 or r['cycles_per_second']<=0:raise ValueError('Joint has no motion')
        elif r['axis']!='none' or any(r[k]!=0 for k in ['amplitude_degrees','cycles_per_second','phase_degrees']):
            raise ValueError('Non-joint role cannot carry joint dynamics')
        if role=='reflection' and parent and parent not in by:raise ValueError('Unknown reflection source')

def compile_roles(world, roles, output):
    from world_harness.core import write
    output=Path(output);output.mkdir(parents=True,exist_ok=True);result=[]
    k=np.asarray(world['intrinsics']);width=1344;height=768
    for r in roles:
        item=dict(r);obj=world['objects'][r['object_id']]
        p=Path(world['source'])/obj['geometry']['path']
        if sha(p)!=obj['geometry']['sha256']:raise ValueError('Role source changed')
        with np.load(p) as z:data={key:z[key].copy() for key in z.files}
        tr=np.asarray(obj['transform']);data['xyz']=data['xyz']@tr[:3,:3].T+tr[:3,3]
        # Store all roles and retain evidence even when not rendered as geometry.
        dst=output/(r['object_id']+'.npz');np.savez_compressed(dst,**data)
        item.update(path=str(dst.resolve()),sha256=sha(dst))
        if r['role']=='actor_joint':
            xyz=data['xyz'];good=xyz[:,2]>1e-6
            if not good.any():raise ValueError('Joint has no positive-depth support')
            uv=xyz[good]@k.T;uv=uv[:,:2]/uv[:,2:]
            target=np.array(r['pivot_uv'])*[width-1,height-1]
            dist=np.linalg.norm(uv-target,axis=1);i=int(np.argmin(dist))
            if dist[i]>max(width,height)*.05:raise ValueError('Joint pivot not supported by observed part')
            item['pivot_world']=xyz[good][i].tolist()
            item['pivot_pixel_residual']=float(dist[i])
        result.append(item)
    write(output/'roles.json',dict(roles=result,initial_camera=np.eye(4).tolist(),world_sha256=None,
        scope='Measured surface geometry with agent-assigned coarse motion; not recovered full anatomy'))
    return result

def layers(roles, pose, displacement, time_seconds, moving):
    result=[]
    for r in roles:
        if r['role'] not in ('camera_attached','actor_rigid','actor_joint'):continue
        if sha(r['path'])!=r['sha256']:raise ValueError('Frozen role asset changed')
        with np.load(r['path']) as z:a={k:z[k] for k in z.files}
        xyz=a['xyz']
        if r['role']=='camera_attached':xyz=xyz@pose[:3,:3].T+pose[:3,3]
        else:
            if r['role']=='actor_joint':
                phase=np.deg2rad(r['phase_degrees'])
                angle=r['amplitude_degrees']*(np.sin(2*np.pi*r['cycles_per_second']*time_seconds+phase)-np.sin(phase))
                rot=Rotation.from_euler(r['axis'],angle,degrees=True).as_matrix();pivot=np.array(r['pivot_world'])
                xyz=(xyz-pivot)@rot.T+pivot
            xyz=xyz+displacement
        result.extend(surface_layers(xyz,a))
    return result

def render_exclusions(roles):
    return [r['object_id'] for r in roles if r['role']!='world_static']
