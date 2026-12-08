"""Translate a native reference into backend containers, never resample it."""
from pathlib import Path
import shutil
import numpy as np
from input_bundle import validate, sha


def decoded_rgb(path):
    import av
    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format='rgb24') for frame in container.decode(video=0)])


def prepare(folder, model, arm):
    folder = Path(folder)
    receipt = validate(folder, model, arm)
    if arm == 'baseline':
        return receipt
    if model == 'wan13':
        frames = decoded_rgb(folder / 'reference.mp4')
        with (folder / 'control.npz').open('xb') as stream:
            np.savez_compressed(stream, frames=frames)
    elif model in ('wan22', 'nano'):
        with (folder / 'reference.mp4').open('rb') as src, (folder / 'control.mp4').open('xb') as dst:
            shutil.copyfileobj(src, dst)
    elif model not in ('h3', 'ltx'):
        raise ValueError('Unknown backend')
    return verify(folder, model, arm)


def verify(folder, model, arm):
    folder = Path(folder)
    receipt = validate(folder, model, arm)
    if arm == 'harness':
        if model == 'wan13':
            with np.load(folder / 'control.npz', allow_pickle=False) as archive:
                frames = archive['frames']
            expected = decoded_rgb(folder / 'reference.mp4')
            if frames.dtype != np.uint8 or not np.array_equal(frames, expected):
                raise ValueError('Control array is not the native reference RGB sequence')
            receipt['files_sha256']['control.npz'] = sha(folder / 'control.npz')
        elif model in ('wan22', 'nano'):
            if sha(folder / 'control.mp4') != sha(folder / 'reference.mp4'):
                raise ValueError('Control video differs from the native reference')
            receipt['files_sha256']['control.mp4'] = sha(folder / 'control.mp4')
    receipt['control_adapter'] = 'container_only_no_temporal_or_spatial_resampling'
    return receipt
