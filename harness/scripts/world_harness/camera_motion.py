"""Camera intent computed with the same +Z projection convention as the renderer."""
import numpy as np


def summarize_camera_path(cameras, expected_action=None):
    poses = np.asarray(cameras, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2 or not np.isfinite(poses).all():
        raise ValueError('Expected a finite camera-to-world path with at least two poses')
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError('Invalid homogeneous camera poses')
    rotations = poses[:, :3, :3]
    if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-6) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-6):
        raise ValueError('Camera rotations must be proper orthonormal matrices')
    delta = poses[-1, :3, 3] - poses[0, :3, 3]
    local = rotations[0].T @ delta
    steps = np.diff(poses[:, :3, 3], axis=0)
    step_local = np.einsum('nji,nj->ni', rotations[:-1], steps)
    relative = rotations[0].T @ rotations
    angles = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
    fixed = bool(np.max(angles) < 1e-6)
    stationary = bool(np.max(np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)) < 1e-7)
    tolerance = max(1e-7, float(np.linalg.norm(steps, axis=1).sum()) * 1e-6)
    translation = 'stationary' if stationary else 'mixed'
    axis_actions = {0: ('left', 'right'), 1: ('up', 'down'), 2: ('backward', 'forward')}
    if fixed and not stationary:
        axis = int(np.argmax(np.abs(local)))
        others = [i for i in range(3) if i != axis]
        direction = 1 if local[axis] > 0 else -1
        if np.all(np.abs(step_local[:, others]) <= tolerance) and np.all(direction * step_local[:, axis] >= -tolerance):
            translation = axis_actions[axis][direction > 0]
    yaw = np.unwrap(np.arctan2(relative[:, 0, 2], relative[:, 2, 2]))
    result = dict(policy='renderer_camera_motion_v1',
        convention='camera-to-world; columns are camera axes in world coordinates; camera +X is right, +Y down, +Z forward; projection uses positive camera Z. Not OpenGL -Z forward.',
        translation=translation, viewing_direction_fixed=fixed, camera_position_fixed=stationary,
        displacement_in_start_camera_axes=local.tolist(),
        path_length_relative_units=float(np.linalg.norm(steps, axis=1).sum()),
        yaw_progression_degrees=float(np.rad2deg(yaw[-1] - yaw[0])),
        evidence_limit='Prescribed renderer motion only; not an estimate of achieved generated-camera pose. Units are relative, not metres.')
    if expected_action in ('W', 'S', 'A', 'D'):
        intended = {'W': 'forward', 'S': 'backward', 'A': 'left', 'D': 'right'}[expected_action]
        result.update(expected_action=expected_action, expected_translation=intended,
                      task_path_consistent=bool(fixed and translation == intended))
    return result
