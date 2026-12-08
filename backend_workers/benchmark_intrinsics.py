"""Benchmark camera provenance, kept separate from renderer/estimated cameras.

These five selected video backends do not consume a numeric K in their current
adapters. Transforming benchmark K here is for audit, not an invented model input
or a replacement for the VGGT camera used to construct an existing scene.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from input_bundle import sha
from inference_contract import pixel_transform, transform_intrinsics
from model_contracts import profile

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'third_party/WorldMark').is_dir())


def field_of_view(k, size):
    k = np.asarray(k, float)
    # Raster edges are half a pixel outside the first/last pixel centers.
    return [float(np.degrees(np.arctan((length - .5 - center) / focal)
                            - np.arctan((-.5 - center) / focal)))
            for focal, center, length in ((k[0, 0], k[0, 2], size[0]),
                                         (k[1, 1], k[1, 2], size[1]))]


def worldmark(view, domain, image_index, model, *, pixel_policy='center_crop'):
    if view not in ('first_view', 'third_view') or domain not in ('real', 'style'):
        raise ValueError('Invalid WorldMark split')
    if type(image_index) is not int or not 0 <= image_index < 25:
        raise ValueError('Invalid WorldMark image index')
    base = ROOT / 'third_party/WorldMark/arena_inputs' / view
    source = base / (domain + '_intrinsics') / f'{image_index:03d}_intrinsics.npy'
    image = base / domain / f'{image_index:03d}.jpg'
    values = np.load(source, allow_pickle=False)
    if values.shape != (4,) or not np.isfinite(values).all() or min(values[:2]) <= 0:
        raise ValueError('Invalid official [fx, fy, cx, cy]')
    fx, fy, cx, cy = map(float, values)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    with Image.open(image) as frame:
        size = frame.size
    p = profile(model)
    recipe = pixel_transform(size, (p['width'], p['height']), policy=pixel_policy)
    native = transform_intrinsics(k, recipe['pixel_affine'])
    return dict(benchmark='worldmark', image=str(image), image_sha256=sha(image),
                source=str(source), source_sha256=sha(source), original_size=list(size),
                original_intrinsic=k.tolist(), pixel_recipe=recipe,
                transformed_official_intrinsic=native.tolist(),
                original_fov_degrees=field_of_view(k, size),
                transformed_official_fov_degrees=field_of_view(native, recipe['target_size']),
                numeric_intrinsics_supplied_to_video_model=False,
                renderer_intrinsic=None, renderer_intrinsic_status='bind separately to the actual world',
                scope='Source camera and image-transform audit; no estimator replacement, physical-scale or model-FOV claim')
