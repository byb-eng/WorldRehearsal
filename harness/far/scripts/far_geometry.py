"""Partition-preserving render extraction; never move local faces with distant ones."""
import numpy as np
from world_harness.static_structure import surface_layers

def selected_layers(data,chosen,transform,gray=176):
    chosen=np.asarray(chosen,bool);faces=data['faces'][chosen]
    if chosen.shape!=(len(data['faces']),):raise ValueError('Face selector shape mismatch')
    if not len(faces):return []
    # Compact each partition instead of copying the entire mixed mesh once per
    # partition. Shared boundary vertices are duplicated only at that boundary.
    ids,remap=np.unique(faces,return_inverse=True)
    payload=dict(data);payload['faces']=remap.reshape(-1,3).astype(np.int32)
    for field in ('face_gray','face_partition'):
        if field in data:payload[field]=data[field][chosen]
    selected={tuple(sorted(f)) for f in faces.tolist()}
    for field in ('edge_faces','structure_faces'):
        if field in data:
            keep=np.array([tuple(sorted(f)) in selected for f in data[field]],bool)
            payload[field]=np.searchsorted(ids,data[field][keep]).astype(np.int32)
    tr=np.asarray(transform);xyz=data['xyz'][ids]@tr[:3,:3].T+tr[:3,3]
    return surface_layers(xyz,payload,gray)

def apply_recipe(layers,recipe):
    a=np.asarray(recipe['anchor']);origin=a[:3,3];factor=recipe['factor']
    return [(origin+factor*(v-origin),f,g) for v,f,g in layers]
