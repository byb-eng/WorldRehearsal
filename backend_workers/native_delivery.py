"""Deliver native video and its true final frame without trimming or retiming."""
from pathlib import Path
import shutil
from fractions import Fraction
from input_bundle import video_info, sha
from model_contracts import profile


def deliver(source, destination, model):
    import av
    from av.video.reformatter import Interpolation
    source, destination = Path(source), Path(destination)
    p = profile(model)
    observed = video_info(source)
    expected = (p['frames'], Fraction(p['fps']), [p['width'], p['height']])
    actual = (observed['frames'], Fraction(observed['fps_num'], observed['fps_den']), observed['size'])
    if actual != expected:
        raise ValueError(f'Backend output differs from native contract: {actual} != {expected}')
    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / name for name in ('generated.mp4', 'last.png')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Preserve prior delivery; reconcile it instead of overwriting')
    flags = Interpolation.BILINEAR | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT
    with av.open(str(source)) as container:
        for frame in container.decode(video=0):
            last = frame
        image = last.to_image(interpolation=flags)
    # Byte-for-byte copy: no ffmpeg resampling or output encoder in this path.
    with source.open('rb') as src, paths[0].open('xb') as dst:
        shutil.copyfileobj(src, dst)
    if sha(source) != sha(paths[0]):
        raise IOError('Native output transfer checksum mismatch')
    with paths[1].open('xb') as stream:
        image.save(stream, format='PNG')
    return dict(model=model, frames=observed['frames'], native_frames=observed['frames'],
                fps=p['fps'], width=p['width'], height=p['height'],
                sha256=sha(paths[0]), native_sha256=sha(source), last_sha256=sha(paths[1]),
                output_trimmed=False, output_retimed=False,
                last_frame_index=observed['frames']-1,
                first_to_last_seconds=observed['first_to_last_seconds'])
