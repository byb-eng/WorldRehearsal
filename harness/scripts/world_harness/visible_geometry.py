"""Rasterize frozen object surfaces for image-space geometric correspondence.

The scaffold is deliberately absent: it is a rendering guide, not an observed
surface. All visible objects occlude, including objects ineligible as anchors.
"""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

from .core import sha


class SurfaceRaster:
    def __init__(self, cache):
        source = Path(__file__).resolve().parents[1] / 'memobench_mesh_raster.cpp'
        cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
        library = cache / ('raster-' + sha(source)[:16] + '.so')
        if not library.exists():
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC',
                            str(source), '-o', str(library)], check=True)
        self.library = ctypes.CDLL(str(library))
        self.fn = self.library.raster_depth
        self.fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.POINTER(ctypes.c_float)]
        self.fn.restype = None

    def depth(self, xyz, faces, intrinsic, shape, camera=None):
        from .append_only_space import rigid
        camera = rigid(np.eye(4) if camera is None else camera)
        xyz = np.ascontiguousarray((np.asarray(xyz) - camera[:3, 3]) @ camera[:3, :3], dtype=np.float64)
        faces = np.ascontiguousarray(faces, dtype=np.int32)
        k = np.ascontiguousarray(intrinsic, dtype=np.float64)
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError('Invalid intrinsics')
        h, w = shape
        out = np.empty((h, w), np.float32)
        self.fn(xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(faces),
            k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), w, h, .0001,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def world(self, world, intrinsic, shape, camera=None):
        from .append_only_space import validate_mesh
        depth = np.full(shape, np.inf, np.float32)
        owner = np.full(shape, -1, np.int32)
        objects = list(world['objects'])
        for index, key in enumerate(objects):
            item = world['objects'][key]
            if not item['visible']:
                continue
            path = Path(world['source']) / item['geometry']['path']
            if sha(path) != item['geometry']['sha256']:
                raise ValueError('Frozen geometry changed')
            xyz, faces = validate_mesh(path)
            tr = np.asarray(item['transform'])
            xyz = xyz @ tr[:3, :3].T + tr[:3, 3]
            current = self.depth(xyz, faces, intrinsic, shape, camera)
            closer = current < depth
            depth[closer] = current[closer]; owner[closer] = index
        return depth, owner, objects


def interior_anchors(depth, owner, eligible, margin=2, stride=4):
    """Select by image support alone, before examining registration residuals."""
    import cv2
    mask = np.zeros(depth.shape, np.uint8)
    kernel = np.ones((margin * 2 + 1,) * 2, np.uint8)
    for index in eligible:
        region = ((owner == index) & np.isfinite(depth)).astype(np.uint8)
        mask |= cv2.erode(region, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    grid = np.zeros(depth.shape, bool); grid[::stride, ::stride] = True
    return mask.astype(bool) & grid
