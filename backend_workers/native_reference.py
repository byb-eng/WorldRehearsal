"""Native reference production using the existing harness surface rasterizer.

Run in an isolated process: the historical rasterizer uses process-global canvas
dimensions. No scaffold grid, frame retiming, image stretching, or depth changes.
Dynamic layer callback must use the supplied absolute path timestamp and pose.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import numpy as np
from input_bundle import video_info
from model_contracts import clock, profile
from reference_camera import write_camera


def render(folder, model, world, *, camera_inputs, dynamic_layers=None):
    from scene_harness.render import sized_renderer, reference_frame, encoder, finish
    import inspect
    from world_harness.scene import BundleRenderer
    from interactive_reference import ROOT
    sources = {Path(inspect.getfile(fn)).resolve() for fn in (sized_renderer, BundleRenderer, render)}
    sources.add(Path(ROOT) / 'scripts/memobench_mesh_raster.cpp')
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    p = profile(model)
    width, height = p['width'], p['height']
    camera = write_camera(folder / 'camera.npz', model=model, **camera_inputs)
    renderer = sized_renderer(deepcopy(world), folder / 'cache', width, height)
    # Replace the legacy fixed-1344 resize with the actual composed pixel map.
    renderer.k = camera['intrinsic'].copy()
    renderer.aa = np.array([[2., 0, .5], [0, 2., .5], [0, 0, 1.]]) @ renderer.k
    renderer.grid = lambda pose: np.zeros((768, 1344), np.uint8)
    base_layers = list(renderer.layers)
    process = encoder(folder / 'reference.mp4', width, height, p['fps'], gray=True)
    hashes = []
    try:
        for index, (pose, timestamp) in enumerate(zip(camera['c2w'], camera['times'])):
            renderer.layers = base_layers + (list(dynamic_layers(pose, float(timestamp))) if dynamic_layers else [])
            frame = reference_frame(renderer, pose, (width, height))
            if frame.shape != (height, width):
                raise ValueError('Rasterizer did not produce native canvas')
            process.stdin.write(frame.tobytes())
            hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
            if index in (0, p['frames'] - 1):
                from PIL import Image
                Image.fromarray(frame).save(folder / ('first.png' if index == 0 else 'last.png'))
    finally:
        finish(process)
    actual = video_info(folder / 'reference.mp4')
    if (actual['frames'], actual['fps_num'], actual['fps_den'], actual['size']) != (p['frames'], p['fps'], 1, [width, height]):
        raise ValueError('Encoded reference failed native contract')
    receipt = dict(model=model, clock=clock(model).receipt(), decoded=actual,
                   raw_frame_sha256=hashes, scaffold_grid=False, retimed=False,
                   execution_sources_sha256=source_hashes,
                   intrinsic=camera['intrinsic'].tolist(),
                   scope='Native reference raster only; caller owns scale, geometry and motion semantics')
    (folder / 'render_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
