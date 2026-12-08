"""Fuse complete object-masked depth observations in one world coordinate frame.

Unknown voxels are not surfaces. One-view support is retained and counted;
agreement with every input view is not required merely to keep a surface.
"""
import numpy as np
from skimage.measure import marching_cubes

from .edit import orient as face_toward_camera


def points_for_view(view):
    depth, mask = view['depth'], view['mask']
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    local = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(view['intrinsic']).T) * depth[y, x, None]
    camera = view['camera']
    return local @ camera[:3, :3].T + camera[:3, 3]


def fuse(views, voxel_size=.015, max_voxels=2000000):
    if not views or voxel_size <= 0 or max_voxels < 1000:
        raise ValueError('Invalid fusion configuration')
    clouds = [points_for_view(v) for v in views]
    points = np.concatenate(clouds)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('Insufficient finite object support')
    low, high = points.min(0), points.max(0)
    voxel = float(voxel_size)
    while True:
        origin = low - 4 * voxel
        shape = np.ceil((high - low) / voxel).astype(int) + 9
        if np.prod(shape) <= max_voxels: break
        voxel *= 1.15
    truncation = 3 * voxel
    total = int(np.prod(shape))
    numerator = np.zeros(total, np.float32); weights = np.zeros(total, np.float32)
    counts = np.zeros(total, np.uint16)
    for start in range(0, total, 65536):
        stop = min(total, start + 65536)
        indices = np.stack(np.unravel_index(np.arange(start, stop), tuple(shape)), axis=1)
        xyz = origin + indices * voxel
        for view in views:
            camera = view['camera']; depth = view['depth']; h, w = depth.shape
            local = (xyz - camera[:3, 3]) @ camera[:3, :3]
            projected = local @ view['intrinsic'].T
            uv = projected[:, :2] / np.maximum(projected[:, 2:], 1e-12)
            valid = (local[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
            xy = np.rint(np.where(valid[:, None], uv, 0)).astype(int)
            x, y = xy.T
            sampled = depth[y, x]
            sdf = sampled - local[:, 2]
            valid &= view['mask'][y, x] & np.isfinite(sampled) & (sampled > 0) & (sdf >= -truncation)
            confidence = np.asarray(view.get('confidence', np.ones_like(depth)), dtype=float)
            positive = confidence[np.isfinite(confidence) & (confidence > 0)]
            normalizer = np.percentile(positive, 95) if len(positive) else 1.
            contribution = np.clip(np.nan_to_num(confidence[y, x] / max(normalizer, 1e-8), nan=0), .05, 1.)
            ids = np.flatnonzero(valid)
            numerator[start + ids] += (np.clip(sdf[ids] / truncation, -1, 1) * contribution[ids]).astype('float32')
            weights[start + ids] += contribution[ids].astype('float32')
            counts[start + ids] += 1
    known = (weights > 0).reshape(tuple(shape))
    field = np.ones(total, np.float32)
    field[weights > 0] = numerator[weights > 0] / weights[weights > 0]
    field = field.reshape(tuple(shape))
    if not ((field[known] < 0).any() and (field[known] > 0).any()):
        raise ValueError('No observed zero crossing')
    vertices, faces, _, _ = marching_cubes(field, level=0, mask=known, allow_degenerate=False)
    # A crossing against unknown space must not become a guessed cap or wall.
    cells = np.floor(vertices[faces].mean(1)).astype(int)
    cells = np.clip(cells, 0, shape - 2)
    supported = np.ones(len(faces), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                supported &= known[cells[:, 0] + dx, cells[:, 1] + dy, cells[:, 2] + dz]
    faces = faces[supported]
    if not len(faces): raise ValueError('No fully observed surface cells')
    world = vertices * voxel + origin
    # These local windows view the same exposed side; orientation is explicit.
    faces = face_toward_camera(world, faces, views[0]['camera'])
    used = np.unique(faces); remap = np.full(len(world), -1, dtype=np.int32); remap[used] = np.arange(len(used))
    count_grid = counts.reshape(tuple(shape))
    nearest = np.rint(vertices[used]).astype(int)
    support_count = count_grid[nearest[:, 0], nearest[:, 1], nearest[:, 2]]
    return world[used], remap[faces], dict(voxel_size=voxel, truncation=truncation,
        grid_shape=shape.tolist(), observed_voxels=int(known.sum()), source_points=[len(c) for c in clouds],
        vertex_view_support_counts={str(int(k)):int(v) for k,v in zip(*np.unique(support_count,return_counts=True))},
        geometry_origin='joint depth fusion; unknown space is not completed', old_occupancy_subtraction=False)
