"""Compile render inputs at native timestamps, before reference rasterization.

The caller supplies an already calibrated, continuous world-space trajectory.
This module never invents a scene scale, holds a short trajectory's tail, or
normalizes its endpoints to fit a model's frame count.
"""
from pathlib import Path
import numpy as np
from inference_contract import sample_poses, transform_intrinsics, world_to_model_pixels
from model_contracts import clock, profile


def compile_camera(model, *, source_times, source_c2w, world_intrinsic,
                   original_to_world, original_to_model, path_start):
    c = clock(model)
    times = c.times(path_start)
    poses = sample_poses(source_times, source_c2w, times)
    affine = world_to_model_pixels(original_to_world, original_to_model)
    intrinsic = transform_intrinsics(world_intrinsic, affine)
    p = profile(model)
    return dict(c2w=poses, times=times, intrinsic=intrinsic,
                source_intrinsic=np.asarray(world_intrinsic, float),
                pixel_affine=affine,
                original_to_world=np.asarray(original_to_world, float),
                original_to_model=np.asarray(original_to_model, float),
                canvas=np.array([p['width'], p['height']], dtype=np.int64))


def write_camera(path, **kwargs):
    data = compile_camera(**kwargs)
    # Do not overwrite a camera belonging to an existing/frozen submission.
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **data)
    return data
