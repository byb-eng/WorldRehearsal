"""Common live hooks for a NEW run; model transports retain their own contract.

This is not a replay controller. It wraps the normal live SceneStore renderer,
conditioning agent and observed-world builder. No cached historical tail is read.
"""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from PIL import Image

RELEASE = Path(__file__).resolve().parents[1]
POLICY = 'shared_harness_v2_1_candidate'


def verify_release():
    from world_harness.core import read, sha
    import sys
    for name, module in list(sys.modules.items()):
        if name.startswith(('scene_harness.', 'world_harness.', 'wbench_harness.')):
            source = getattr(module, '__file__', None)
            if source and not Path(source).resolve().is_relative_to(RELEASE):
                raise ValueError('Controller imported a different frozen harness: '+name)
    receipt = read(RELEASE / 'release.json')
    for name, digest in receipt['sources'].items():
        if sha(RELEASE / name) != digest:
            raise ValueError('Frozen candidate source changed: ' + name)
    return receipt


def bind_foreground_task(case, task, actor, receipt):
    """Apply the agent decision to task and actor clocks together, without IDs."""
    from first_person_contract import bind_task
    from world_harness.core import fingerprint
    task = bind_task(case, task, receipt)
    actor = deepcopy(actor)
    if len(task['segments']) != len(actor['segments']):
        raise ValueError('Actor/task segment count differs')
    for segment, spec in zip(task['segments'], actor['segments']):
        if spec['species'] != 'none':
            raise ValueError('First-person image-plane adapter cannot replace a controlled actor')
        if len(spec['roots']) != len(segment['cameras']):
            raise ValueError('Actor and camera frame clocks differ')
        spec['cameras_sha256'] = fingerprint(segment['cameras'])
        # The global role list still hides old attached world meshes and informs
        # new-observation selection. Only their duplicate rendering is removed.
        spec['motion_roles'] = [r for r in spec.get('motion_roles', [])
                                if r['role'] != 'camera_attached']
    return task, actor


def foreground_hooks(folder, task, initial):
    from world_harness.core import read, sha
    from scene_harness import live, conditioning
    from first_person_contract import composite, prompt_context
    from wbench_harness import lastframe_masks
    folder = Path(folder)
    receipt = read(folder / 'receipt.json')
    if not receipt['ready'] or not receipt['motion_ready']:
        raise ValueError('Unresolved foreground/motion contract')
    if receipt['image_sha256'] != sha(initial) or receipt['alpha_sha256'] != sha(folder/'foreground_mask.png'):
        raise ValueError('Foreground evidence changed')
    binding = task.get('first_person_contract', {})
    if binding.get('locomotion') != receipt['locomotion'] or binding.get('components') != [c['name'] for c in receipt['components']]:
        raise ValueError('Task was not compiled with this foreground contract')
    alpha = np.asarray(Image.open(folder/'foreground_mask.png').convert('L'), float)/255.
    previous_frame = live.reference_frame
    def frame(renderer, pose, output_size=None):
        return composite(previous_frame(renderer, pose, output_size), alpha)
    live.reference_frame = frame
    context = prompt_context(receipt)
    previous_agent = conditioning.agent
    def author(stage, payload, images, schema, instructions, validator, **kwargs):
        return previous_agent(stage, dict(payload, first_person_contract=context), images,
            schema, instructions+'\nFIRST-PERSON MOTION AND FOREGROUND:\n'+json.dumps(context),
            validator, **kwargs)
    conditioning.agent = author
    # New masks must be assigned by role, not by stale initial object IDs.
    lastframe_masks.INSTRUCTIONS += ('\nViewer-carried components identified in the initial RGB: '
        + json.dumps(receipt['components'])
        + '. Reidentify these visible components in the actual new RGB. Preserve their appearance '
          'memory, exclude them from static-world geometry. Do not apply this binding to scenery. '
          'Explicitly released/manipulated objects follow the current task instead.')
    return receipt


def install(root, task_case, model, *, perspective, actor_plan=None, foreground=None,
            far_settings=None, far_agent=None):
    """Install before configure/advance, after transport selection, once per process.

The caller must pass a freshly prepared task with the approved motion contract.
It must keep the normal conditioning stages and real observed-world update.
"""
    from world_harness.core import read, sha, write
    from scene_harness import live
    verify_release()
    if getattr(live, '_shared_harness_runtime', None):
        raise ValueError('One shared runtime per process')
    if model not in ('h3', 'ltx', 'nano', 'wan22', 'wan13'):
        raise ValueError('This release currently integrates H3 and LTX only')
    if perspective not in ('first_person','third_person'):
        raise ValueError('Mixed perspective needs an explicit per-segment contract')
    root, task_case = Path(root).resolve(), Path(task_case).resolve()
    if (root/'live_run.json').exists() and not (root/'shared_harness_install.json').exists():
        raise ValueError('Cannot upgrade an old run in place')
    task = read(task_case/'config.json')
    if perspective == 'first_person' and foreground is None:
        raise ValueError('First-person foreground contract is required, even if no components are visible')
    if perspective == 'third_person' and actor_plan is None:
        raise ValueError('Third-person actor/camera contract is required')
    binding = dict(policy=POLICY, model=model, perspective=perspective, seed=42,
        release_sha256=sha(RELEASE/'release.json'), task_sha256=sha(task_case/'config.json'),
        actor_sha256=sha(actor_plan) if actor_plan else None,
        foreground_sha256=sha(Path(foreground)/'receipt.json') if foreground else None,
        far_settings=far_settings, memory='existing causal visual memory and scoped appearance',
        prompt='endpoint-first evidence, model-specific authorship',
        update='actual generated last-frame observation; no historical tail replay', grid=False)
    p = root/'shared_harness_install.json'
    if p.exists() and read(p) != binding:
        raise ValueError('Frozen common-runtime binding changed')
    import harness_endpoint_memory, harness_conditional_identity, harness_no_grid
    harness_endpoint_memory.install()
    harness_conditional_identity.install()
    from historical_image_policy import INSTRUCTIONS as memory_instructions
    from scene_harness import conditioning
    original_author = conditioning.agent
    def agent_only(stage, context, images, schema, instructions, validator, **kwargs):
        context = dict(context, image_memory_candidate_eligible=False,
                       historical_image_policy='agent_evidence_only_for_all_models')
        return original_author(stage, context, images, schema,
                               instructions+'\n'+memory_instructions, validator, **kwargs)
    conditioning.agent = agent_only
    from recovery_fixes import install as recovery
    recovery()
    if actor_plan:
        from wbench_harness.v6_runtime import install as actor
        if foreground:
            plan = read(actor_plan)
            if any(r['role']=='camera_attached' for s in plan['segments'] for r in s.get('motion_roles', [])):
                raise ValueError('Remove duplicate attached meshes through bind_foreground_task first')
        actor(actor_plan, model)
    elif model == 'ltx':
        from model_input_adapter import install as profile
        profile(RELEASE/'profiles/ltx.json', 'LTX-2.5 Layout-to-Render')
    if model in ('nano','wan22','wan13'):
        from model_input_adapter import install as nano_profile
        model_profile=read(RELEASE/'profiles'/f'{model}.json')
        nano_profile(RELEASE/'profiles'/f'{model}.json', model_profile['backend'])
    if foreground:
        # Install role selection even for a camera-only task without an actor.
        if not actor_plan:
            from wbench_harness.update_roles import install as update_roles
            update_roles(dict(motion_roles=[]))
        foreground_hooks(foreground, task, task_case/'t01/input/initial.png')
    from far_runtime import install as far
    manager = far(root, task_case, far_settings, far_agent)
    harness_no_grid.install()
    write(p, binding)
    previous_prepare = live.prepare
    def prepare(r, t, number):
        verify_release()
        if Path(r).resolve() != root or Path(t).resolve() != task_case:
            raise ValueError('Common runtime used for a different case')
        if read(p) != binding:
            raise ValueError('Runtime binding changed during generation')
        return previous_prepare(r, t, number)
    live.prepare = prepare
    live._shared_harness_runtime = POLICY
    return manager
