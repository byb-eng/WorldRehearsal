"""Coordinate adapter for WBench's historical third-person pose convention.

The upstream orbit uses world +Y up, but its [right, up, forward] basis
has determinant -1. Convert positions AND axes into a consistent OpenCV
world, then put the whole path in its initial camera frame. Never project
an improper rotation with scipy: that produces discontinuous orientations.
"""
import numpy as np

POLICY = 'wbench-orbit-opencv-v2'


def validate_poses(poses):
    p = np.asarray(poses, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (4, 4) or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Expected finite Nx4x4 poses, N >= 2')
    r = p[:, :3, :3]
    if not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous row')
    if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6):
        raise ValueError('Nonorthogonal camera axes')
    if not np.allclose(np.linalg.det(r), 1, atol=1e-6):
        raise ValueError('Improper camera rotation: determinant must be +1; adapt the source coordinate convention before interpolation')
    return p


def adapt_orbit(poses):
    p = np.array(poses, dtype=np.float64, copy=True)
    if p.ndim != 3 or p.shape[1:] != (4, 4) or not np.isfinite(p).all():
        raise ValueError('Invalid source orbit')
    if not np.allclose(np.linalg.det(p[:, :3, :3]), -1, atol=1e-6):
        raise ValueError('Adapter expects the historical reflected orbit basis; refusing double conversion')
    # Express world height in OpenCV down coordinates. Resolve camera right
    # from world-up and viewing direction, then derive down by cross product.
    world_conversion = np.diag([1., -1., 1.])
    p[:, :3, 3] = p[:, :3, 3] @ world_conversion
    forward = p[:, :3, 2] @ world_conversion
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.cross(forward, [0., -1., 0.])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(forward, right)
    p[:, :3, :3] = np.stack([right, down, forward], axis=2)
    validate_poses(p)
    # One global transform, not one reset per turn: adjacent endpoints match.
    origin = p[0].copy()
    p[:, :3, :3] = origin[:3, :3].T @ p[:, :3, :3]
    p[:, :3, 3] = (p[:, :3, 3] - origin[:3, 3]) @ origin[:3, :3]
    return validate_poses(p)
