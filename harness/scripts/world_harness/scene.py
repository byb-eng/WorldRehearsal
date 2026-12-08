"""Reviewed scene bundles tying object geometry, masks, appearance and state.

Single-image 2.5D geometry. Editable transforms are explicit coarse-world edits,
not inferred physics. Assets stay immutable; world revisions carry transforms.
"""
import ctypes
import os
from pathlib import Path
import subprocess

from .core import read, write, sha, freeze_copy, verify_files, fingerprint


def object_signature(obj):
    return fingerprint({k: obj[k] for k in ['geometry', 'transform', 'visible', 'state_version']})


def observed_surface_mask(mask, depth, confidence, mode):
    import numpy as np
    finite=np.isfinite(depth)&(depth>0)
    if mode=='observed_surface':return mask&finite
    if mode=='depth_surface':return mask&finite&(confidence>=np.percentile(confidence,10))
    raise ValueError('Unsupported observed surface mode')


def validate_bundle(world, require_approval=True):
    root = Path(world['source'])
    if sha(root / 'manifest.json') != world['bundle_sha256']:
        raise ValueError('Scene manifest changed')
    manifest = read(root / 'manifest.json')
    verify_files(root, manifest['files_sha256'])
    if require_approval:
        approval = read(root / 'approval.json')
        if approval.get('decision') != 'approve' or approval['manifest_sha256'] != world['bundle_sha256']:
            raise ValueError('Scene has not been approved at this exact version')
        if sha(root / 'approval.json') != world.get('approval_sha256'):
            raise ValueError('Scene approval changed')
    for obj in world['objects'].values():
        verify_files(root, {obj['geometry']['path']: obj['geometry']['sha256']})
    return root, manifest


def mesh(mask, depth, k):
    import numpy as np
    y, x = np.nonzero(mask)
    points = (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T) * depth[y, x, None]
    ids = np.full(mask.shape, -1, np.int32); ids[y, x] = np.arange(len(x))
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    faces = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    faces = faces[(faces >= 0).all(1)]
    if len(faces):
        z = points[faces, 2]
        faces = faces[z.max(1) / z.min(1) <= 1.08]
    return points, faces

def fitted_surface_depth(mask, depth, confidence):
    """Robust inverse-depth plane, only for an explicitly selected planar object.

    Preserve observed support and approximate depth range. This is a coarse
    geometry assumption, not a new depth measurement or hidden-back completion.
    """
    import numpy as np
    valid=mask & np.isfinite(depth) & (depth>0)
    y,x=np.nonzero(valid)
    if len(x)<20:raise ValueError('Too few observed pixels for a fitted surface')
    h,w=depth.shape
    design=np.column_stack((x/max(w-1,1),y/max(h-1,1),np.ones(len(x))))
    target=1/depth[valid].astype(float)
    weights=np.clip(confidence[valid].astype(float),0,None)
    weights=np.maximum(weights/max(float(np.max(weights)),1e-8),.1)
    robust=np.ones_like(weights)
    for _ in range(6):
        scale=np.sqrt(weights*robust)
        fit=np.linalg.lstsq(design*scale[:,None],target*scale,rcond=None)[0]
        residual=np.abs(design@fit-target)
        spread=max(float(np.median(residual))*1.4826,1e-8)
        robust=np.minimum(1.,1.5*spread/np.maximum(residual,1e-8))
    low,high=np.quantile(depth[valid],[.02,.98])
    result=depth.copy()
    result[valid]=np.clip(1/np.maximum(design@fit,1/high),low,high)
    return result,valid


def build_bundle(perception, output, scene_id, selection=None, description='', background_mode='scaffold', structure_policy=None):
    """Selection may explicitly name candidate masks; choices and overrides persist."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    perception, output = Path(perception).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pm = read(perception / 'perception.json'); verify_files(perception, pm['files_sha256'])
    if not isinstance(description, str) or len(description) > 4000:
        raise ValueError('Appearance description must be a short, explicitly reviewed string')
    if background_mode not in ['scaffold', 'surface']:
        raise ValueError('Unknown background rendering mode')
    config = dict(scene_id=scene_id, perception_sha256=sha(perception / 'perception.json'), selection=selection or {}, description=description,
                  background_mode=background_mode)
    if structure_policy is not None:
        from .static_structure import POLICY
        if structure_policy != POLICY:raise ValueError('Unknown structure policy')
        config['structure_policy'] = structure_policy
    if (output / 'build_request.json').exists() and read(output / 'build_request.json') != config:
        raise ValueError('Use a new bundle directory for changed selection')
    write(output / 'build_request.json', config)
    if (output / 'manifest.json').exists():
        world = read(output / 'world_candidate.json'); validate_bundle(world, False); return world
    freeze_copy(perception / 'initial.png', output / 'initial.png')
    freeze_copy(perception / 'perception.json', output / 'perception_receipt.json')
    d = np.load(perception / 'depth.npz')
    depth, confidence, small_k, k = [d[n].copy() for n in ['depth', 'confidence', 'processed_intrinsic', 'intrinsic']]
    # Relative coordinate units: median observed depth = 3. No metric claim.
    scale = 3 / float(np.median(depth)); depth *= scale
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0) & (confidence >= np.percentile(confidence, 10))
    excluded = np.zeros((768, 1344), bool)
    records = read(perception / 'segmentation.json')['queries']
    for row in records:
        if row['role'] == 'exclude':
            for candidate in row['candidates']:
                if candidate['score'] >= .65:
                    excluded |= np.asarray(Image.open(perception / candidate['path'])) > 0
    occupied = np.zeros_like(excluded)
    objects, flags = {}, []
    initial = np.asarray(Image.open(output / 'initial.png').convert('RGB'))
    overlay = initial.copy()
    for row in records:
        if row['role'] != 'object':
            continue
        if structure_policy:
            from .static_structure import plain_ground
            if plain_ground(row.get('label','')):continue
        desired = (selection or {}).get(row['id'])
        options = [c for c in row['candidates'] if c['score'] >= .6]
        if desired:
            options = [c for c in row['candidates'] if c['path'] == desired]
        if not options:
            flags.append('missing_object:' + row['id']); continue
        candidate = options[0]
        region = (np.asarray(Image.open(perception / candidate['path'])) > 0) & ~excluded & ~occupied
        small = cv2.resize(region.astype('uint8'), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        mode = row.get('geometry_mode', 'depth_surface')
        object_depth = depth.copy()
        if mode == 'robust_plane':
            if not (small & valid).any():
                flags.append('no_valid_depth:' + row['id']); continue
            object_depth[:] = np.median(depth[small & valid])
            geometry_mask = small
        elif mode == 'fitted_plane':
            if structure_policy is None:raise ValueError('Fitted geometry requires reviewed structure policy')
            object_depth,geometry_mask=fitted_surface_depth(small,depth,confidence)
            flags.append('agent_selected_planar_approximation:'+row['id'])
        elif mode in ('depth_surface','observed_surface'):
            if mode=='observed_surface' and structure_policy is None:
                raise ValueError('Low-confidence observed surface requires explicit reviewed structure policy')
            geometry_mask = observed_surface_mask(small,depth,confidence,mode)
            if mode=='observed_surface':flags.append('low_confidence_observed_surface:'+row['id'])
        else:
            raise ValueError('Unsupported geometry approximation')
        xyz, faces = mesh(geometry_mask, object_depth, small_k)
        if not len(faces):
            flags.append('empty_mesh:' + row['id']); continue
        occupied |= region
        folder = output / 'objects' / row['id']; folder.mkdir(parents=True, exist_ok=True)
        edge_mask = geometry_mask & ~(cv2.erode(geometry_mask.astype('uint8'), np.ones((3,3), 'uint8')) > 0)
        gy, gx = np.nonzero(geometry_mask)
        edge_faces = faces[np.any(edge_mask[gy,gx][faces],axis=1)]
        detail = {}
        if structure_policy:
            from .static_structure import surface_detail, structural_lines
            detail, receipt = surface_detail(initial, geometry_mask, object_depth, small_k, faces,
                include_lines=structural_lines(row.get('label','')))
            write(folder/'structure.json', receipt)
        np.savez_compressed(folder / 'geometry.npz', xyz=xyz, faces=faces, edge_faces=edge_faces, **detail)
        Image.fromarray(region.astype('uint8') * 255).save(folder / 'initial_mask.png')
        y, x = np.nonzero(region); bbox = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
        Image.fromarray(initial[bbox[1]:bbox[3], bbox[0]:bbox[2]]).save(folder / 'appearance.png')
        prefix = 'objects/' + row['id'] + '/'
        objects[row['id']] = dict(id=row['id'], label=row.get('label', row['id']),
            geometry=dict(path=prefix+'geometry.npz', sha256=sha(folder/'geometry.npz'), approximation=mode),
            initial_mask=dict(path=prefix+'initial_mask.png', sha256=sha(folder/'initial_mask.png')),
            appearance=dict(path=prefix+'appearance.png', sha256=sha(folder/'appearance.png'), source='initial_observation'),
            initial_bbox=bbox, centroid=xyz.mean(0).tolist(), transform=np.eye(4).tolist(), visible=True,
            state_version=0, state_source='initial_observation', selection=candidate)
        if row.get('fixed_structure') is True:
            objects[row['id']]['observed_mobility']='static'
        elif row.get('stationary_observation') is True:
            objects[row['id']]['observed_mobility']='stationary_now'
        overlay[region] = (.6*initial[region] + .4*np.array([255, 80, 50])).astype('uint8')
    bgmask = cv2.resize((~excluded & ~occupied).astype('uint8'), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    xyz, faces = mesh(bgmask & valid, depth, small_k)
    np.savez_compressed(output / 'background.npz', xyz=xyz, faces=faces)
    overlay[excluded] = (.6*initial[excluded] + .4*np.array([40, 100, 255])).astype('uint8')
    Image.fromarray(overlay).save(output / 'selection.jpg')
    Image.fromarray(excluded.astype('uint8')*255).save(output / 'excluded_mask.png')
    write(output / 'camera.json', dict(intrinsic=k.tolist(), width=1344, height=768,
        source='VGGT predicted intrinsics', first_camera_yaw_deg=0., metric_scale=False))
    world = dict(schema_version=2, scene_id=scene_id, coordinate_frame='opencv_c2w_initial', source=str(output),
        background=dict(path='background.npz', sha256=sha(output/'background.npz'), gray=255, render_mode=background_mode),
        objects=objects, intrinsics=k.tolist(), appearance_description=description,
        description_source='assistant/user initial-image review; no future video',
        render_scale=1., bounds=dict(yaw_min=-30., yaw_max=30.),
        assumptions=['static visible 2.5D surfaces', 'relative scale', 'unseen surfaces unknown', 'no physical dynamics'],
        flags=flags, original_image_sha256=sha(output/'initial.png'))
    # BundleRenderer checks the immutable manifest only after preview creation.
    renderer = BundleRenderer(world, output / 'preview_cache', validate=False)
    sheet = Image.new('RGB', (3*448, 2*280), 'white'); draw = ImageDraw.Draw(sheet)
    from interactive_reference import camera_path
    for i, angle in enumerate([-20, -10, 0, 10, 20]):
        frame = renderer.frame(camera_path(angle, angle, 1)[0])
        Image.fromarray(frame).save(output / f'preview_yaw_{angle}.png')
        x, y = (i % 3)*448, (i // 3)*280
        sheet.paste(Image.fromarray(frame).resize((448, 256)), (x, y+24)); draw.text((x+6, y+5), f'yaw {angle}', fill='black')
    sheet.paste(Image.fromarray(initial).resize((448, 256)), (896, 304)); draw.text((902, 285), 'input', fill='black')
    sheet.save(output / 'review.jpg')
    files = {str(f.relative_to(output)): sha(f) for f in output.rglob('*') if f.is_file()
             and 'preview_cache' not in f.parts and f.name not in ['manifest.json', 'world_candidate.json', 'world.json', 'approval.json']}
    write(output / 'manifest.json', dict(schema_version=2, scene_id=scene_id, files_sha256=files,
        perception_source=str(perception), perception_sha256=sha(perception/'perception.json'),
        geometry_scale=scale, flags=flags, code_sha256=sha(__file__), inference_approved=False))
    world['bundle_sha256'] = sha(output / 'manifest.json')
    write(output / 'world_candidate.json', world)
    return world


def approve_bundle(root, reviewer, reason, reviewed_files, allow_flags=None):
    root = Path(root)
    world = read(root / 'world_candidate.json'); validate_bundle(world, False)
    if not reviewer or not reason or not {'selection.jpg', 'review.jpg'} <= set(reviewed_files):
        raise ValueError('Review selection and view previews, and record reviewer/reason')
    if set(world['flags']) - set(allow_flags or []):
        raise ValueError('Unresolved scene flags require explicit handling')
    receipt = dict(decision='approve', reviewer=reviewer, reason=reason, allowed_flags=allow_flags or [],
        manifest_sha256=world['bundle_sha256'], reviewed_files={n: sha(root/n) for n in reviewed_files})
    if (root / 'approval.json').exists() and read(root/'approval.json') != receipt:
        raise ValueError('Approval immutable; create another scene version')
    write(root/'approval.json', receipt)
    world['approval_sha256'] = sha(root/'approval.json'); write(root/'world.json', world)
    return world


class BundleRenderer:
    """Reuse tested grid/raster math; render each object's actual current transform."""
    def __init__(self, world, cache, validate=True):
        import numpy as np
        from interactive_reference import Scene, ROOT
        self.world = world; self.cache = Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        root = validate_bundle(world)[0] if validate else Path(world['source'])
        self.layers = []
        # The scaffold is the background reference, not a texture behind an
        # opaque full-image depth mesh. Keep the estimated background geometry
        # as an asset, but render it only in the explicitly selected surface mode.
        # Missing mode preserves old, frozen bundles exactly.
        mode = world['background'].get('render_mode', 'surface')
        if mode not in ['scaffold', 'surface']:
            raise ValueError('Unknown background rendering mode')
        for asset, transform, visible in [(world['background'], np.eye(4), mode == 'surface')] + [
            (o['geometry'], np.asarray(o['transform'], float), o['visible']) for o in world['objects'].values()]:
            if not visible:
                continue
            data = np.load(root / asset['path']); xyz, faces = data['xyz'], data['faces']
            if transform.shape != (4, 4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
                raise ValueError('Invalid object transform')
            xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
            from .static_structure import surface_layers
            self.layers.extend(surface_layers(xyz, data, asset.get('gray', 176)))
        self.k = np.asarray(world['intrinsics'], float); self.scale = world['render_scale']
        self.aa = np.array([[2., 0, .5], [0, 2., .5], [0, 0, 1.]]) @ self.k
        cpp = ROOT / 'scripts/memobench_mesh_raster.cpp'; lib = self.cache / ('raster-' + sha(cpp)[:16] + '.so')
        if not lib.exists():
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', str(cpp), '-o', str(lib)], check=True)
        self.lib = ctypes.CDLL(str(lib)); self.fn = self.lib.raster_depth
        self.fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_float)]
        self.fn.restype = None
        self.lines = []
        bounds = [(-4, 4), (-2, 2), (-4, 6)]
        for normal in range(3):
            axes = [a for a in range(3) if a != normal]
            for plane in bounds[normal]:
                for fixed, vary in [axes, axes[::-1]]:
                    for t in np.arange(bounds[fixed][0], bounds[fixed][1]+.5, .5):
                        a, b = np.zeros(3), np.zeros(3); a[normal] = b[normal] = plane; a[fixed] = b[fixed] = t
                        a[vary], b[vary] = bounds[vary]; self.lines.append((a, b))
        self.depth = Scene.depth.__get__(self)
        self.grid = Scene.grid.__get__(self)
        self.frame = Scene.frame.__get__(self)
        from .spatial_reference import setup
        setup(self,root)

    def render(self, folder, start, end):
        import numpy as np
        from PIL import Image
        from interactive_reference import camera_path
        import hashlib
        import time
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        requested = dict(world_sha256=fingerprint(self.world), start_yaw_deg=start, end_yaw_deg=end)
        if (folder/'reference_manifest.json').exists():
            old = read(folder/'reference_manifest.json')
            if any(old[k] != v for k, v in requested.items()) or sha(folder/'reference.mp4') != old['reference_sha256']:
                raise ValueError('Frozen reference changed')
            return old
        started = time.perf_counter(); poses = camera_path(start, end)
        command = [os.environ.get('HARNESS_FFMPEG', '/usr/bin/ffmpeg'), '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '1344x768',
            '-r', '24', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '0', '-pix_fmt', 'yuv420p', str(folder/'reference.mp4')]
        process = subprocess.Popen(command, stdin=subprocess.PIPE); hashes = []; cached = None
        error = None
        try:
            for i, pose in enumerate(poses):
                if cached is None or start != end:
                    cached = self.frame(pose)
                process.stdin.write(cached.tobytes()); hashes.append(hashlib.sha256(cached.tobytes()).hexdigest())
                if i in [0, 21]:
                    Image.fromarray(cached).save(folder / ('reference_first.png' if i == 0 else 'reference_last.png'))
        except Exception as exc:
            error = exc
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError as exc:
                error = error or exc
            returncode = process.wait()
        if returncode != 0 or error:
            raise RuntimeError('Reference encoding failed') from error
        np.savez_compressed(folder/'action_camera.npz', c2w=poses, intrinsic=np.repeat(self.k[None], 22, axis=0))
        record = dict(**requested, frames=22, fps=24, pixel_sha256=hashes, reference_sha256=sha(folder/'reference.mp4'),
            geometry_sha256=self.world['bundle_sha256'], render_and_encode_s=time.perf_counter()-started,
            object_state_signatures={k: object_signature(o) for k, o in self.world['objects'].items()},
            camera_basis='planned or reliable image estimate; not physical ground truth')
        write(folder/'reference_manifest.json', record)
        return record
