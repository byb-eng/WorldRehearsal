"""Versioned MP4-to-RGB conversion for segment conditioning.

This fixes a measured swscale rounding bias, not model/VAE illumination drift.
Do not add exposure compensation or override source matrix/range metadata here.
"""

LEGACY = 'pyav_default_v1'
ACCURATE = 'pyav_accurate_full_chroma_v1'
POLICIES = (LEGACY, ACCURATE)


def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError(f'Unknown RGB decode policy: {policy!r}')
    return policy


def preview_request(video, config):
    """Keep old requests byte-for-byte compatible; new experiments opt in."""
    request = dict(video=str(video))
    if 'rgb_decode_policy' in config:
        request['rgb_decode_policy'] = validate_policy(config['rgb_decode_policy'])
    return request


def frame_image(frame, policy):
    validate_policy(policy)
    if policy == LEGACY:
        return frame.to_image()
    from av.video.reformatter import Interpolation
    # ACCURATE_RND alone worsened drift in our PyAV 18 probe. Both flags are
    # needed. Preserve the decoder's matrix/range handling and image dimensions.
    flags = (Interpolation.BILINEAR | Interpolation.ACCURATE_RND |
             Interpolation.FULL_CHR_H_INT)
    return frame.to_image(interpolation=flags)


def verify_preview(receipt, request):
    expected = validate_policy(request.get('rgb_decode_policy', LEGACY))
    actual = receipt.get('rgb_decode_policy', LEGACY)
    if actual != expected:
        raise ValueError(f'Preview decoder mismatch: expected {expected}, got {actual}')


def runtime_record(policy):
    import av
    validate_policy(policy)
    return dict(rgb_decode_policy=policy, pyav_version=av.__version__,
                ffmpeg_libraries={k: list(v) for k, v in av.library_versions.items()},
                exposure_adjustment=False)


def rollout_preview(video, config, segment):
    """Apply an audited future-segment rollout without rewriting frozen inputs.

    A durable preview request wins on resume, including a legacy request created
    by an older live controller after the rollout was scheduled.
    """
    from pathlib import Path
    from world_harness.core import read, sha
    segment = Path(segment)
    request = preview_request(video, config)
    marker = segment.parent/'rgb_decode_rollout.json'
    if not marker.exists():
        return request, None
    rollout = read(marker)
    if rollout['policy'] != ACCURATE:
        raise ValueError('Unknown decode rollout')
    worker = Path(rollout['worker_script'])
    if sha(worker) != rollout['worker_sha256']:
        raise ValueError('Decode rollout worker changed')
    module = worker.parent/'world_harness/video_color.py'
    if sha(module) != rollout['module_sha256']:
        raise ValueError('Decode rollout module changed')
    saved = segment/'review_preview_request.json'
    if saved.exists():
        request = read(saved)
        if request['video'] != str(video):
            raise ValueError('Saved preview video identity changed')
        validate_policy(request.get('rgb_decode_policy', LEGACY))
    elif int(segment.name[1:]) >= rollout['from_segment']:
        request['rgb_decode_policy'] = ACCURATE
    selected = str(worker) if request.get('rgb_decode_policy') == ACCURATE else None
    return request, selected
