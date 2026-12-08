"""Boundary checks in a fixed world frame; development thresholds only."""
import numpy as np


def pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('Invalid camera pose')
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise ValueError('Invalid camera homogeneous row')
    rotation = value[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6):
        raise ValueError('Camera rotation must be rigid')
    return value


def check_boundary(previous, planned_start, measured_start, *, scene_depth,
                   max_angle_degrees=1., max_translation_fraction=.01):
    if not np.isfinite(scene_depth) or scene_depth <= 0:
        raise ValueError('Positive frozen-world scene depth is required')
    if not (np.isfinite(max_angle_degrees) and 0 < max_angle_degrees <= 180
            and np.isfinite(max_translation_fraction) and max_translation_fraction > 0):
        raise ValueError('Invalid continuity limits')
    previous, planned_start, measured_start = map(pose, (previous, planned_start, measured_start))
    angle = float(np.rad2deg(np.arccos(np.clip(
        (np.trace(previous[:3, :3].T @ measured_start[:3, :3]) - 1) / 2, -1, 1))))
    distance = float(np.linalg.norm(previous[:3, 3] - measured_start[:3, 3]))
    exact_start = bool(np.allclose(previous, planned_start, rtol=0, atol=1e-9))
    return dict(accepted=exact_start and angle <= max_angle_degrees
                and distance / scene_depth <= max_translation_fraction,
                planned_start_matches_previous=exact_start,
                measured_boundary_angle_degrees=angle,
                measured_boundary_translation_world_units=distance,
                measured_boundary_translation_depth_fraction=distance / scene_depth,
                scene_depth_world_units=float(scene_depth),
                limits=dict(angle_degrees=max_angle_degrees,
                            translation_depth_fraction=max_translation_fraction),
                thresholds_validated_across_cases=False,
                scope='boundary only; sparse observations do not prove per-frame continuity',
                old_geometry_optimized=False)


def check_same_action_speed(previous_pair, next_pair, *, previous_dt, next_dt,
                            scene_depth, max_angular_change_degrees_s=1.,
                            max_linear_change_depth_fraction_s=.01):
    """Compare adjacent motion estimates for a continued identical action.

Pairs may span sampled frames; such checks measure average speeds, not every
frame's smoothness. An intentional task-action change requires another policy.
"""
    import cv2
    if not all(np.isfinite(x) and x > 0 for x in (previous_dt, next_dt, scene_depth)):
        raise ValueError('Positive sample intervals and scene depth are required')
    if not all(np.isfinite(x) and x >= 0 for x in (
            max_angular_change_degrees_s, max_linear_change_depth_fraction_s)):
        raise ValueError('Invalid velocity limits')
    def velocity(pair, dt):
        if len(pair) != 2:raise ValueError('Need two camera samples per interval')
        a,b=map(pose,pair)
        angular=np.rad2deg(cv2.Rodrigues(a[:3,:3].T@b[:3,:3])[0].ravel())/dt
        linear=(b[:3,3]-a[:3,3])@a[:3,:3]/dt
        return angular,linear
    aw,av=velocity(previous_pair,previous_dt);bw,bv=velocity(next_pair,next_dt)
    angular_change=float(np.linalg.norm(bw-aw))
    linear_change=float(np.linalg.norm(bv-av)/scene_depth)
    return dict(accepted=angular_change<=max_angular_change_degrees_s
                and linear_change<=max_linear_change_depth_fraction_s,
        previous_angular_speed_degrees_s=aw.tolist(),next_angular_speed_degrees_s=bw.tolist(),
        angular_velocity_change_degrees_s=angular_change,
        linear_velocity_change_depth_fraction_s=linear_change,
        previous_interval_seconds=float(previous_dt),next_interval_seconds=float(next_dt),
        thresholds_validated_across_cases=False,
        scope='average motion over supplied intervals; same-action continuation only')
