"""Immutable scene snapshots; the current scene may supersede old regions."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
from pathlib import Path

import numpy as np

from world_harness.core import read, write, sha, fingerprint, freeze_copy
from world_harness.append_only_space import validate_mesh


def verify_world(world):
    for asset in [world['background']] + [o['geometry'] for o in world['objects'].values()]:
        path = Path(world['source']) / asset['path']
        if sha(path) != asset['sha256']:
            raise ValueError('Scene asset identity changed')
        validate_mesh(path)
    for obj in world['objects'].values():
        transform = np.asarray(obj['transform'])
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError('Invalid region transform')


class SceneStore:
    def __init__(self, root):
        self.root = Path(root).resolve()

    @contextmanager
    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / 'write.lock').open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def snapshot(self, digest):
        record = read(self.root / 'revisions' / (digest + '.json'))
        if fingerprint(record) != digest:
            raise ValueError('Scene revision changed')
        verify_world(record['world'])
        for item in record.get('evidence',[]):
            if sha(item['path'])!=item['sha256']:
                raise ValueError('Published evidence identity changed')
        return record

    def current(self):
        head = read(self.root / 'HEAD.json')
        return head['revision'], self.snapshot(head['revision'])

    def _commit(self, record):
        digest = fingerprint(record)
        path = self.root / 'revisions' / (digest + '.json')
        if path.exists() and read(path) != record:
            raise ValueError('Immutable revision collision')
        write(path, record)
        write(self.root / 'HEAD.json', dict(revision=digest))
        return digest

    def initialize(self, world_path):
        with self.lock():
            world = read(world_path)
            verify_world(world)
            if (self.root / 'HEAD.json').exists():
                head, record = self.current()
                initial = read(self.root / 'initial.json')
                if initial['source_sha256'] != sha(world_path):
                    raise ValueError('Cannot change the replay initial scene')
                return head
            # Retain source paths; every read checks content, old assets are never edited.
            world = deepcopy(world)
            for obj in world['objects'].values():
                obj.setdefault('evidence_origin', 'initial_observation')
            record = dict(parent=None, world=world, round=0, action='initialize',
                          evidence=[], physical_truth_verified=False)
            digest = self._commit(record)
            write(self.root / 'initial.json', dict(revision=digest, source_sha256=sha(world_path)))
            return digest

    def asset(self, source):
        validate_mesh(source)
        digest = sha(source)
        path = self.root / 'assets' / (digest + '.npz')
        freeze_copy(source, path)
        return dict(path=str(path), sha256=digest)

    def publish(self, parent, world, round_number, evidence, plan, validation):
        with self.lock():
            head, previous = self.current()
            if head != parent:
                raise ValueError('Stale scene update')
            if round_number != previous['round'] + 1:
                raise ValueError('Observation rounds must be processed in order')
            if (validation.get('accepted') is not True or
                    validation.get('candidate_sha256') != fingerprint(world) or
                    validation.get('parent_revision') != parent or
                    validation.get('plan_sha256') != fingerprint(plan)):
                raise ValueError('Missing validation of this exact scene edit')
            old=previous['world']
            for field in ('coordinate_frame','intrinsics','render_scale','background'):
                if world.get(field)!=old.get(field):
                    raise ValueError('Persistent world coordinate/lens/scaffold changed: '+field)
            removed=set(old['objects'])-set(world['objects'])
            edited={key for key in set(old['objects'])&set(world['objects'])
                    if old['objects'][key]['geometry']!=world['objects'][key]['geometry']
                    or old['objects'][key]['transform']!=world['objects'][key]['transform']}
            replacements={key for op in plan.get('operations',[]) if isinstance(op,dict)
                          for key in op.get('replace_ids',[])}
            if (removed|edited)-replacements:
                raise ValueError('Existing world geometry changed without an explicit region update')
            added=set(world['objects'])-set(old['objects'])
            signatures={(o['geometry']['sha256'],fingerprint(o['transform'])) for o in old['objects'].values()}
            if any((world['objects'][key]['geometry']['sha256'],fingerprint(world['objects'][key]['transform'])) in signatures for key in added):
                raise ValueError('Existing surface duplicated under a new ID')
            if added or removed or edited:
                anchor=validation.get('world_anchor')
                if not anchor or sha(anchor['path'])!=anchor['sha256']:
                    raise ValueError('Geometry update requires fixed-world localization')
                anchored=read(anchor['path'])
                if anchored.get('accepted') is not True or anchored.get('parent_world_sha256')!=fingerprint(old):
                    raise ValueError('Fixed-world localization does not support this world update')
                selection=validation.get('mask_selection_admission')
                if selection:
                    from .mask_admission import verify
                    verify(selection,parent,world)
                else:
                    review=validation.get('visual_review')
                    if not review or sha(review['path'])!=review['sha256']:
                        raise ValueError('Geometry update requires bound visual review before publication')
                    decision=read(review['path'])
                    if (decision.get('accepted') is not True or decision.get('candidate_sha256')!=fingerprint(world)
                            or decision.get('parent_revision')!=parent):
                        raise ValueError('Visual review belongs to another world update')
            verify_world(world)
            for item in evidence:
                if sha(item['path']) != item['sha256']:
                    raise ValueError('Observation evidence changed')
            record = dict(parent=parent, world=deepcopy(world), round=round_number,
                          action='update' if world != previous['world'] else 'keep',
                          evidence=evidence, plan=plan, validation=validation,
                          physical_truth_verified=False)
            return self._commit(record)

    def rollback(self, target, reason):
        """Append a rollback revision, retaining both the failed and target snapshots."""
        if not reason:
            raise ValueError('Rollback needs a reason')
        with self.lock():
            head, previous = self.current()
            ancestors = set()
            cursor = head
            while cursor is not None:
                ancestors.add(cursor)
                cursor = self.snapshot(cursor)['parent']
            if target not in ancestors:
                raise ValueError('Rollback target is not a historical revision')
            record = dict(parent=head, world=self.snapshot(target)['world'], round=previous['round'],
                          action='rollback', target=target, reason=reason, evidence=[],
                          physical_truth_verified=False)
            return self._commit(record)
