"""One durable transaction per segment: plan -> condition -> candidate -> commit.

The single atomic state document is authoritative. Generated observations are
evidence, never implicit edits to the coarse world or physical ground truth.
Adapters own rendering/model details; the core has only standard-library deps.
"""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze_copy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha(source) != sha(destination):
            raise ValueError(f'Frozen artifact changed: {destination}')
    else:
        tmp = destination.with_name(destination.name + '.copying')
        shutil.copyfile(source, tmp)
        tmp.replace(destination)
    return sha(destination)


def verify_files(folder, manifest, *, workers=1):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('File verification workers must be an integer from 1 to 8')
    folder = Path(folder).resolve()
    def verify(item):
        name, digest = item
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or sha(path) != digest:
            raise ValueError(f'Artifact changed: {name}')
    if workers == 1:
        for item in manifest.items():
            verify(item)
    else:
        # Shared-mount small-file latency dominates large asset manifests.
        # Hash every file on every call; no stat/mtime cache substitutes for SHA.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(verify, manifest.items()):
                pass


class YawPlanner:
    """First supported action space, not a claim of general 6-DoF planning."""
    name = 'yaw_rule_v1'

    def plan(self, state, action):
        if set(action) != {'delta_yaw_deg'}:
            raise ValueError('v1 supports only delta_yaw_deg')
        delta = action['delta_yaw_deg']
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or abs(delta) > 15:
            raise ValueError('Finite yaw action within +/-15 degrees required')
        start = state['planned_pose']['yaw_deg']
        end = start + delta
        if abs(end) > 30:
            raise ValueError('Current scene adapter supports cumulative yaw within +/-30 degrees')
        return dict(start_yaw_deg=start, end_yaw_deg=end, frames=22, fps=24,
                    pose_basis='commanded; actual generated pose may differ',
                    after=dict(yaw_deg=end), world=deepcopy(state['world']))


class NoMemory:
    name = 'none'

    def select(self, state, plan):
        return []


class Harness:
    def __init__(self, root):
        self.root = Path(root).resolve()

    @contextmanager
    def lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / '.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another operation owns this session; no duplicate submission') from None
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def status(self):
        return read(self.root / 'state.json')

    def save(self, state, event, **details):
        state['events'].append(dict(at=time.time(), event=event, **details))
        write(self.root / 'state.json', state)

    def asset(self, path):
        path = (self.root / path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Session asset escapes root')
        return path

    def initialize(self, initial, world, config=None, yaw_deg=0., origin='external_observation'):
        config = config or {}
        seed = config.get('seed', 0)
        if config.get('model', 'base50') not in ['base50', 'turbo8'] or type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('Invalid model configuration or seed')
        if origin not in ['external_observation', 'generated_observation']:
            raise ValueError('Declare initial observation provenance')
        if not math.isfinite(yaw_deg) or abs(yaw_deg) > 30:
            raise ValueError('Initial nominal yaw outside supported range')
        if not isinstance(world, dict) or not world.get('coordinate_frame') or not world.get('source'):
            raise ValueError('World requires coordinate_frame and source provenance')
        nominal = self.initial_nominal_pose(config, yaw_deg)
        if not isinstance(nominal, dict) or not nominal:
            raise ValueError('Adapter must supply a nonempty nominal state')
        fingerprint(nominal)  # Reject non-JSON and nonfinite adapter state.
        with self.lock():
            if (self.root / 'state.json').exists():
                raise ValueError('Session already initialized')
            initial_hash = freeze_copy(initial, self.root / 'observations/initial.png')
            write(self.root / 'world/000000.json', world)
            state = dict(schema_version=1, session_id=uuid.uuid4().hex, revision=0,
                config=config or {}, config_sha256=fingerprint(config or {}),
                world=dict(version=0, path='world/000000.json', sha256=sha(self.root / 'world/000000.json')),
                planned_pose=deepcopy(nominal), observed_pose=None, authoritative_state=None,
                current_observation='initial', pending=None, steps={}, events=[],
                memories=[dict(id='initial', path='observations/initial.png', sha256=initial_hash,
                    origin=origin, status='accepted', world_version=0, revision=0,
                    nominal_pose=deepcopy(nominal), observed_pose=None,
                    trusted_world_fact=False, retrieval_eligible=False)])
            self.save(state, 'initialized')
            return state

    def initial_nominal_pose(self, config, yaw_deg):
        """Adapters may define another command state without claiming measurement."""
        return dict(yaw_deg=yaw_deg)

    def validate(self, state):
        if fingerprint(state['config']) != state['config_sha256']:
            raise ValueError('Frozen run config changed')
        world = state['world']
        if sha(self.asset(world['path'])) != world['sha256']:
            raise ValueError('World version changed in place')
        current = next(m for m in state['memories'] if m['id'] == state['current_observation'])
        if sha(self.asset(current['path'])) != current['sha256']:
            raise ValueError('Current observation changed')
        return current

    def prepare(self, request_id, action, planner=None, memory_policy=None):
        if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', request_id):
            raise ValueError('Invalid request ID')
        planner, memory_policy = planner or YawPlanner(), memory_policy or NoMemory()
        with self.lock():
            state = self.status()
            current = self.validate(state)
            for step in state['steps'].values():
                if step['request_id'] == request_id:
                    old = read(self.asset(step['plan_path']))
                    if old['action'] != action or old['planner'] != planner.name or old['memory_policy'] != memory_policy.name:
                        raise ValueError('Request ID reused with different action or policy')
                    return deepcopy(step)
            if state['pending']:
                raise ValueError('Resolve the pending segment first')
            sid = uuid.uuid4().hex
            plan = dict(schema_version=1, step_id=sid, session_id=state['session_id'],
                source_revision=state['revision'], action=action, planner=planner.name,
                memory_policy=memory_policy.name, input_observation=deepcopy(current),
                config=deepcopy(state['config']), **planner.plan(deepcopy(state), deepcopy(action)))
            plan['memory_selection'] = memory_policy.select(deepcopy(state), deepcopy(plan))
            plan_path = f'steps/{sid}/plan.json'
            write(self.asset(plan_path), plan)
            step = dict(id=sid, request_id=request_id, source_revision=state['revision'],
                        status='planned', plan_path=plan_path, plan_sha256=sha(self.asset(plan_path)))
            state['steps'][sid] = step
            state['pending'] = sid
            self.save(state, 'planned', step_id=sid)
            return deepcopy(step)

    def checked_step(self, state, sid):
        self.validate(state)
        step = state['steps'][sid]
        if state['pending'] != sid or state['revision'] != step['source_revision']:
            raise ValueError('Stale segment or no pending segment')
        if sha(self.asset(step['plan_path'])) != step['plan_sha256']:
            raise ValueError('Frozen plan changed')
        return step, read(self.asset(step['plan_path']))

    def run(self, sid, builder, backend, inspector):
        # Lock spans model call. On crash it releases; resume uses the SAME step
        # and adapter job identity. H3 handles ambiguous HTTP submissions itself.
        with self.lock():
            state = self.status()
            step, plan = self.checked_step(state, sid)
            if step['status'] == 'candidate':
                self.verify_candidate(step)
                return deepcopy(step)
            identity = dict(builder=builder.identity, backend=backend.identity, inspector=inspector.identity)
            if step.get('components', identity) != identity:
                raise ValueError('Cannot change adapters during retry')
            step['components'] = identity
            folder = self.root / 'steps' / sid
            try:
                step['status'] = 'preparing'
                self.save(state, 'preparing', step_id=sid)
                condition_path = folder / 'conditions.json'
                if condition_path.exists():
                    if sha(condition_path) != step.get('conditions_sha256', sha(condition_path)):
                        raise ValueError('Frozen conditions changed')
                    conditions = read(condition_path)
                else:
                    conditions = builder.build(self.root, folder / 'input', plan)
                    write(condition_path, conditions)
                step['conditions_sha256'] = sha(condition_path)
                verify_files(folder / 'input', conditions['files_sha256'])
                step['status'] = 'generating'
                self.save(state, 'generating', step_id=sid)
                result = backend.generate(folder / 'input', folder / 'output', plan)
                verify_files(folder / 'input', conditions['files_sha256'])
                self.checked_step(state, sid)
                inspection = inspector.inspect(folder / 'output', plan, result)
                write(folder / 'inspection.json', inspection)
                if inspection['artifacts_valid'] is not True:
                    raise ValueError('Artifact checks failed')
                candidate = dict(result=result, inspection=inspection,
                    files_sha256={name: sha(folder / 'output' / name)
                                  for name in ['generated.mp4', 'generated_last.png', 'complete.json']})
                write(folder / 'candidate.json', candidate)
                step.update(status='candidate', candidate_sha256=sha(folder / 'candidate.json'))
                step.pop('error', None)
                state['memories'] = [m for m in state['memories'] if m['id'] != sid]
                state['memories'].append(dict(id=sid, path=f'steps/{sid}/output/generated_last.png',
                    sha256=candidate['files_sha256']['generated_last.png'], origin='generated_observation',
                    status='candidate', world_version=plan['world']['version'], revision=state['revision'] + 1,
                    nominal_pose=plan['after'], observed_pose=None, trusted_world_fact=False, retrieval_eligible=False))
                self.save(state, 'candidate_ready', step_id=sid)
            except Exception as exc:
                step.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                self.save(state, 'failed', step_id=sid, error=step['error'])
                raise
            return deepcopy(step)

    def verify_candidate(self, step):
        folder = self.root / 'steps' / step['id']
        if sha(folder / 'conditions.json') != step['conditions_sha256']:
            raise ValueError('Candidate conditions changed')
        verify_files(folder / 'input', read(folder / 'conditions.json')['files_sha256'])
        if sha(folder / 'candidate.json') != step['candidate_sha256']:
            raise ValueError('Candidate record changed')
        candidate = read(folder / 'candidate.json')
        verify_files(folder / 'output', candidate['files_sha256'])
        return candidate

    def decide(self, sid, review):
        """Acceptance advances observation/nominal plan, never physical truth.

        A reviewer or future checker supplies quality evidence. Artifact checks
        alone never claim identity/control/state correctness.
        """
        if review.get('decision') not in ['accept', 'reject'] or not review.get('reviewer') or not review.get('reason'):
            raise ValueError('Decision, reviewer and reason required')
        with self.lock():
            state = self.status()
            step = state['steps'][sid]
            if step['status'] in ['accepted', 'rejected']:
                if step['review'] != review:
                    raise ValueError('Decision already recorded differently')
                return state
            step, plan = self.checked_step(state, sid)
            if review['decision'] == 'accept':
                if step['status'] != 'candidate':
                    raise ValueError('Only inspected candidates can be accepted')
                candidate = self.verify_candidate(step)
                if review.get('video_sha256') != candidate['files_sha256']['generated.mp4']:
                    raise ValueError('Review must identify the exact video')
                pose = review.get('observed_pose')
                if pose is not None:
                    if (not isinstance(pose.get('yaw_deg'), (int, float)) or not math.isfinite(pose['yaw_deg'])
                        or not isinstance(pose.get('confidence'), (int, float)) or not 0 <= pose['confidence'] <= 1
                        or not pose.get('method') or pose.get('image_sha256') != candidate['files_sha256']['generated_last.png']):
                        raise ValueError('Observed pose needs finite yaw, confidence, method and exact image SHA')
                state.update(revision=state['revision'] + 1, current_observation=sid,
                             planned_pose=plan['after'], observed_pose=deepcopy(pose))
                for memory in state['memories']:
                    if memory['id'] == sid:
                        memory.update(status='accepted', observed_pose=deepcopy(pose))
                self.on_accept(state, step, plan, candidate, review)
                step['status'] = 'accepted'
            else:
                step['status'] = 'rejected'
                for memory in state['memories']:
                    if memory['id'] == sid:
                        memory['status'] = 'rejected'
            step['review'] = deepcopy(review)
            state['pending'] = None
            # Decision, revision, observation and audit event commit atomically.
            self.save(state, step['status'], step_id=sid)
            return state

    def on_accept(self, state, step, plan, candidate, review):
        """Optional extension; runs inside the SAME atomic decision transaction."""
        return None

    def revise_world(self, world, reason, source):
        """Explicit coarse-world edit; no automatic writeback of hallucinations."""
        if not reason or source not in ['user_edit', 'external_measurement']:
            raise ValueError('Explicit user edit or external measurement with reason required')
        with self.lock():
            state = self.status()
            self.validate(state)
            if state['pending']:
                raise ValueError('Cannot edit world while a segment is pending')
            previous = read(self.asset(state['world']['path']))
            if world.get('coordinate_frame') != previous['coordinate_frame'] or not world.get('source'):
                raise ValueError('v1 world edits must preserve coordinate frame and provenance')
            version = state['world']['version'] + 1
            path = f'world/{version:06d}.json'
            write(self.asset(path), world)
            state['world'] = dict(version=version, path=path, sha256=sha(self.asset(path)))
            state['revision'] += 1
            self.save(state, 'world_edited', source=source, reason=reason)
            return state
