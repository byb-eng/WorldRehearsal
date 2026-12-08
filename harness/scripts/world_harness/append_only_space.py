"""Versioned reference expansion from generated observations.

The base world and published additions never change. Drafts may be replaced
within a round. Generated surfaces remain hypotheses, including after review.
This module neither estimates depth/pose nor submits video-model requests.
"""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
from pathlib import Path
import re

import numpy as np

from .core import fingerprint, freeze_copy, read, sha, write

POLICY = 'append_only_reference_space_v1'


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', value):
        raise ValueError('Expected a simple unique identifier')
    return value


def rigid(matrix):
    a = np.asarray(matrix, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1])
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5)):
        raise ValueError('Expected a finite rigid camera-to-world transform')
    return a


def validate_mesh(path):
    with np.load(path, allow_pickle=False) as data:
        xyz, faces = data['xyz'], data['faces']
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3
                or not np.isfinite(xyz).all() or faces.ndim != 2 or faces.shape[1] != 3
                or not len(faces) or not np.issubdtype(faces.dtype, np.integer)
                or faces.min() < 0 or faces.max() >= len(xyz)):
            raise ValueError('Invalid triangle mesh')
        if 'face_gray' in data:
            gray=data['face_gray']
            if (gray.shape!=(len(faces),) or not np.issubdtype(gray.dtype,np.integer)
                    or gray.min()<0 or gray.max()>255):raise ValueError('Invalid surface shading')
        for name in ('edge_faces','structure_faces'):
            if name in data:
                detail=data[name]
                if (detail.ndim!=2 or detail.shape[1]!=3 or not np.issubdtype(detail.dtype,np.integer)
                        or (len(detail) and (detail.min()<0 or detail.max()>=len(xyz)))):
                    raise ValueError('Invalid surface detail')
        return xyz.copy(), faces.copy()


def asset_layers(path, gray=176):
    from .static_structure import surface_layers
    xyz,_=validate_mesh(path)
    with np.load(path,allow_pickle=False) as data:
        return surface_layers(xyz,data,gray)


class AppendOnlySpace:
    def __init__(self, root):
        self.root = Path(root).resolve()

    @contextmanager
    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / 'space.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def initialize(self, world_path):
        from .scene import validate_bundle
        with self.lock():
            world = read(world_path)
            validate_bundle(world)
            freeze_copy(world_path, self.root / 'base_world.json')
            state = dict(policy=POLICY, revision=0, base_world_sha256=sha(self.root / 'base_world.json'),
                         coordinate_frame=world['coordinate_frame'], additions={}, rounds=[],
                         generated_geometry_is_ground_truth=False)
            if (self.root / 'state.json').exists():
                return self.state()
            write(self.root / 'state.json', state)
            return state

    def state(self):
        state = read(self.root / 'state.json')
        if state['policy'] != POLICY or sha(self.root / 'base_world.json') != state['base_world_sha256']:
            raise ValueError('Base world or policy changed')
        from .scene import validate_bundle
        validate_bundle(read(self.root / 'base_world.json'))
        # Replay published rounds; editing state.json cannot silently alter history.
        additions = {}
        if len(state['rounds']) != state['revision']:
            raise ValueError('Invalid revision chain')
        parent = dict(state, revision=0, additions={}, rounds=[])
        for index, row in enumerate(state['rounds']):
            path = self.root / 'rounds' / identifier(row['id']) / 'published.json'
            if sha(path) != row['sha256']:
                raise ValueError('Published round changed')
            publication = read(path)
            if publication['parent_sha256'] != fingerprint(parent):
                raise ValueError('Broken parent revision binding')
            if sha(path.parent / 'observation.png') != publication['source']['observation_sha256']:
                raise ValueError('Published observation changed')
            if publication['additions'] or publication['registration'].get('accepted') is True:
                self.verify_registration(publication['registration'])
            for key, asset in publication['additions'].items():
                if key in additions:
                    raise ValueError('Published object replaced')
                self.verify_asset(asset)
                additions[key] = asset
            parent = dict(parent, revision=index + 1, additions=deepcopy(additions),
                          rounds=state['rounds'][:index + 1])
        if additions != state['additions']:
            raise ValueError('Published additions changed')
        return state

    def verify_asset(self, asset):
        for key in ('geometry', 'observation'):
            entry = asset[key]
            path = (self.root / entry['path']).resolve()
            if not path.is_relative_to(self.root) or sha(path) != entry['sha256']:
                raise ValueError('Published asset changed or escapes space')
        validate_mesh(self.root / asset['geometry']['path'])

    def verify_registration(self, registration):
        for key in ('diagnostic', 'protocol'):
            item = registration[key]
            path = (self.root / item['path']).resolve()
            if not path.is_relative_to(self.root) or sha(path) != item['sha256']:
                raise ValueError('Registration evidence changed')
        if registration['basis'] == 'estimated_from_images':
            diagnostic = read(self.root / registration['diagnostic']['path'])
            if (diagnostic.get('accepted') is not True
                    or diagnostic.get('world_sha256') != sha(self.root / 'base_world.json')
                    or diagnostic.get('image_sha256') != registration['image_sha256']
                    or diagnostic.get('protocol_sha256') != registration['protocol']['sha256']
                    or diagnostic.get('old_geometry_optimized') is not False
                    or diagnostic.get('observed_camera') != registration['observed_camera']):
                raise ValueError('Registration decision must match accepted image/world/pose evidence')

    def begin(self, round_id, observation, video, commanded_camera):
        """Bind a completed generated segment; never relabel it external evidence."""
        identifier(round_id)
        rigid(commanded_camera)
        with self.lock():
            state = self.state()
            folder = self.root / 'rounds' / round_id
            request = dict(id=round_id, parent_sha256=fingerprint(state),
                           observation_sha256=sha(observation), video_sha256=sha(video),
                           commanded_camera=commanded_camera, origin='generated_observation')
            if (folder / 'request.json').exists():
                if read(folder / 'request.json') != request:
                    raise ValueError('Round input changed or parent already advanced')
                return request
            folder.mkdir(parents=True, exist_ok=True)
            freeze_copy(observation, folder / 'observation.png')
            write(folder / 'request.json', request)
            return request

    def draft(self, round_id, candidates, conflicts, registration):
        """Replace an unpublished draft. Candidate geometry is already world-aligned.

        Registration diagnostics must come from a separate estimator/reviewer,
        not from the commanded camera or the expansion agent's confidence alone.
        Thresholds belong to that estimator's frozen, logged protocol.
        """
        with self.lock():
            state = self.state()
            folder = self.root / 'rounds' / identifier(round_id)
            request = read(folder / 'request.json')
            if (folder / 'published.json').exists():
                raise ValueError('Published round is immutable')
            if request['parent_sha256'] != fingerprint(state):
                raise ValueError('Stale round')
            if sha(folder / 'observation.png') != request['observation_sha256']:
                raise ValueError('Observation changed')
            if not isinstance(conflicts, list) or any(not isinstance(x, str) for x in conflicts):
                raise ValueError('Conflicts must be recorded explicitly as strings')
            if candidates or registration.get('accepted') is True:
                if (registration.get('basis') not in ('estimated_from_images', 'synthetic_test')
                        or registration.get('image_sha256') != request['observation_sha256']
                        or registration.get('accepted') is not True
                        or registration.get('shared_world_scale') is not True):
                    raise ValueError('Expansion needs accepted image-based pose and shared-scale registration')
                rigid(registration['observed_camera'])
                registration = deepcopy(registration)
                for key in ('diagnostic', 'protocol'):
                    item = registration[key]
                    if sha(item['path']) != item['sha256']:
                        raise ValueError('Registration evidence changed')
                    path = folder / 'evidence' / (item['sha256'] + '.json')
                    freeze_copy(item['path'], path)
                    registration[key] = dict(path=str(path.relative_to(self.root)), sha256=item['sha256'])
                self.verify_registration(registration)
            existing = set(state['additions']) | set(read(self.root / 'base_world.json')['objects'])
            assets = {}
            for item in candidates:
                key = identifier(item['id'])
                if key in existing or key in assets:
                    raise ValueError('Cannot replace or duplicate an existing object ID')
                if not item.get('reason') or item.get('kind') not in ('new_object', 'new_surface'):
                    raise ValueError('Every addition needs a spatial expansion reason and kind')
                parent = item.get('parent_object_id')
                if parent is not None and (parent not in existing or item['kind'] != 'new_surface'):
                    raise ValueError('Only a new surface may refer to an existing object')
                if type(item.get('gray', 176)) is not int or not 0 <= item.get('gray', 176) <= 255:
                    raise ValueError('Invalid grayscale')
                validate_mesh(item['geometry'])
                digest = sha(item['geometry'])
                path = folder / 'assets' / (digest + '.npz')
                freeze_copy(item['geometry'], path)
                assets[key] = dict(id=key, kind=item['kind'], parent_object_id=parent,
                    reason=item['reason'], gray=item.get('gray', 176),
                    geometry=dict(path=str(path.relative_to(self.root)), sha256=digest),
                    observation=dict(path=str((folder / 'observation.png').relative_to(self.root)),
                                     sha256=request['observation_sha256']),
                    origin='generated_hypothesis', trusted_external_fact=False)
            # Content-address the draft: revision and review cannot race silently.
            value = dict(parent_sha256=request['parent_sha256'], additions=assets,
                         conflicts=conflicts, registration=deepcopy(registration))
            digest = fingerprint(value)
            write(folder / 'drafts' / (digest + '.json'), value)
            write(folder / 'draft.json', dict(sha256=digest))
            return digest

    def publish(self, round_id, draft_sha256, review):
        """Commit one reviewed append-only transaction, including a no-addition round."""
        with self.lock():
            state = self.state()
            folder = self.root / 'rounds' / identifier(round_id)
            if not re.fullmatch('[0-9a-f]{64}', draft_sha256):
                raise ValueError('Invalid draft digest')
            draft = read(folder / 'drafts' / (draft_sha256 + '.json'))
            if fingerprint(draft) != draft_sha256:
                raise ValueError('Draft changed')
            if (not review.get('reviewer') or not review.get('reason')
                    or review.get('draft_sha256') != draft_sha256
                    or review.get('decision') != 'accept'
                    or review.get('old_space_unchanged') is not True
                    or (draft['additions'] and review.get('new_space_supported') is not True)):
                raise ValueError('Need explicit review of this exact draft')
            publication = dict(draft, draft_sha256=draft_sha256, review=review,
                               round_id=round_id, source=read(folder / 'request.json'))
            published = folder / 'published.json'
            if published.exists() and read(published) != publication:
                raise ValueError('Published round is immutable')
            # Idempotent replay after commit or after a process exit between the
            # publication write and the single authoritative state write.
            if state['rounds'] and state['rounds'][-1]['id'] == round_id:
                return state
            if draft['parent_sha256'] != fingerprint(state):
                raise ValueError('Stale parent; cannot merge concurrent rounds silently')
            for asset in draft['additions'].values():
                self.verify_asset(asset)
            if draft['additions'] or draft['registration'].get('accepted') is True:
                self.verify_registration(draft['registration'])
            write(published, publication)
            new = deepcopy(state)
            new['additions'].update(draft['additions'])
            new['revision'] += 1
            new['rounds'].append(dict(id=round_id, sha256=sha(published)))
            write(self.root / 'state.json', new)
            return new

    def renderer(self, cache):
        """Use the existing renderer/scaffold plus immutable new mesh layers."""
        from .scene import BundleRenderer
        state = self.state()
        renderer = BundleRenderer(read(self.root / 'base_world.json'), cache)
        added = []
        for asset in state['additions'].values():
            added.extend(asset_layers(self.root / asset['geometry']['path'],asset['gray']))
        renderer.layers.extend(added)
        if hasattr(renderer, 'spatial_static'):
            renderer.spatial_static.extend(added)
        return renderer


def backproject_surface(mask, depth, intrinsic, observed_camera, depth_scale, output):
    """Lift only the selected visible surface; no guessed backside or rescaling fit.

    depth_scale must be established against the existing world's relative scale,
    rather than independently normalizing every generated frame's depth.
    """
    from .scene import mesh
    camera = rigid(observed_camera)
    depth = np.asarray(depth, float)
    mask = np.asarray(mask, bool)
    k = np.asarray(intrinsic, float)
    if (depth.ndim != 2 or depth.shape != mask.shape or k.shape != (3, 3)
            or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1e-10
            or not np.isfinite(depth_scale) or depth_scale <= 0):
        raise ValueError('Need aligned mask/depth/intrinsics and positive shared scale')
    support = mask & np.isfinite(depth) & (depth > 0)
    xyz, faces = mesh(support, depth * depth_scale, k)
    xyz = xyz @ camera[:3, :3].T + camera[:3, 3]
    np.savez_compressed(output, xyz=xyz, faces=faces)
    validate_mesh(output)
    return str(output)
