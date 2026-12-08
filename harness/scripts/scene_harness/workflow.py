"""Versioned launch contract for the unified persistent-scene workflow.

Existing runs retain their historical contracts. A new run records all executable
Python sources before launch and rejects a code/policy change before the next
segment; this prevents a resumed run silently mixing harness implementations.
"""
from pathlib import Path
import ast
from importlib.util import resolve_name
from world_harness.core import read,write,sha,freeze_copy

PROJECT=Path(__file__).resolve().parents[2]
POLICY='harness_v2_1_candidate'
STAGES=[
    'prepared_initial_world_and_original_image',
    'published_world_fixed_camera_reference',
    'causal_memory_selection',
    'ref2va_six_section_authorship',
    'single_prompt_author_and_deterministic_input_integrity',
    'one_durable_h3_job',
    'direction_progression_extent_endpoint_review',
    'bounded_current_and_overlap_frames',
    'resident_multiframe_vggt_shared_anchor_similarity',
    'last_frame_vlm_nouns_then_sam_instances_then_vlm_mask_selection',
    'all_reviewed_lastframe_support_observed_camera_placement',
    'protected_history_and_bound_upstream_mask_selection',
    'persistent_world_commit',
    'actual_reference_generation_comparison']


def configure(root):
    root=Path(root)
    cfg=read(root/'config.json')
    cfg['policy'].update(harness_version='harness_v1',world_update_policy='all_reviewed_support_layered_scene_v1',generation_seed=42,placement_mode='observed_shared_world_v1',geometry_adaptation='shared_observation_similarity_v1',mask_observation='last_current_frame',skip_world_update_on_revisit=True)
    write(root/'config.json',cfg)
    rebuilt=(root/'initial_build/complete.json').exists()
    write(root/'workflow.json',dict(policy=POLICY,stages=STAGES,
        initial_world=('fresh original RGB -> VLM nouns/SAM masks/VLM selection -> agent identities -> VGGT geometry and programmatic initial projection checks' if rebuilt else
                       'verified prepared scene bundle; explicit --rebuild-initial enables raw-image construction'),
        initial_build_receipt_sha256=sha(root/'initial_build/complete.json') if rebuilt else None,
        revisit='skip geometry on reference paths backed by published world observations; deferred attempts do not count; memory/prompt/review still run',
        unsupported_update='retain current world, continue next segment, retry normal update on next observation; no global disable',
        video_quality_retries=0,geometry='one persistent world; fixed reference poses and intrinsics',
        publication='C support union from agent-selected masks; no post-build semantic review; shared-anchor numerical registration and protected-history checks; legacy proxy-depth gate is diagnostic',
        scientific_scope='development workflow; no claim of perfect following or arbitrary-scene validation'))


def source_paths(project=PROJECT):
    scripts=Path(project)/'scripts'
    pending=list((scripts/'scene_harness').glob('*.py'));seen=set()
    while pending:
        path=pending.pop()
        if path in seen or path.name.startswith('test_'):continue
        seen.add(path)
        parts=path.relative_to(scripts).with_suffix('').parts
        package='.'.join(parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            modules=[]
            if isinstance(node,ast.Import):modules=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=(resolve_name('.'*node.level+(node.module or ''),package)
                      if node.level else node.module or '')
                modules=[base]+[base+'.'+a.name for a in node.names]
            for module in modules:
                stem=scripts.joinpath(*module.split('.'))
                for candidate in (stem.with_suffix('.py'),stem/'__init__.py'):
                    if candidate.is_file() and candidate not in seen:pending.append(candidate)
    return sorted(set(seen) | {p for base in (Path(project)/'scripts', Path(project)/'far') for p in base.rglob('*') if p.is_file() and p.suffix in ('.py','.cpp','.h','.json') and '__pycache__' not in p.parts})


def bind(root,project=PROJECT):
    root=Path(root);project=Path(project)
    if not (root/'workflow.json').exists():return  # Archived runs are not silently upgraded.
    if (root/'runtime_contract.json').exists():return verify(root,project)
    control=read(root/'controller_config.json');cfg=read(root/'config.json')
    expected=dict(harness_version='harness_v1',world_update_policy='all_reviewed_support_layered_scene_v1',generation_seed=42,selection_policy='all_major_regions_v1',selection_focus='spatial_entities_v1',
        entity_update_policy='coarse_entity_expansion_v1',placement_mode='observed_shared_world_v1',
        geometry_adaptation='shared_observation_similarity_v1',mask_observation='last_current_frame',publication_standard='coarse_reference',
        skip_world_update_on_revisit=True,max_operations=None)
    if any(cfg['policy'].get(k)!=v for k,v in expected.items()):
        raise ValueError('Unified workflow geometry policy differs; use an explicit experiment branch')
    if control['execution_mode']!='live_closed_loop':raise ValueError('Unified workflow requires live mode')
    sources={str(p.relative_to(project)):sha(p) for p in source_paths(project)}
    for name in sources:freeze_copy(project/name,root/'runtime_source'/name)
    from world_harness.h3_prompt_contract import POLICY as prompt
    from .motion_review import POLICY as review
    record=dict(policy=POLICY,prompt_policy=prompt,motion_review_policy=review,
        workflow_sha256=sha(root/'workflow.json'),controller_sha256=sha(root/'controller_config.json'),
        geometry_policy=cfg['policy'],base_world_sha256=sha(cfg['base_world']),
        initial_image_sha256=sha(cfg['initial_image']),
        sources=sources,source_snapshot=str((root/'runtime_source').resolve()))
    write(root/'runtime_contract.json',record)
    return record


def verify(root,project=PROJECT):
    root=Path(root);project=Path(project)
    if not (root/'workflow.json').exists():return
    if not (root/'runtime_contract.json').exists():raise ValueError('Unified workflow has not been bound before launch')
    record=read(root/'runtime_contract.json');cfg=read(root/'config.json')
    if (record['policy']!=POLICY or record['workflow_sha256']!=sha(root/'workflow.json') or
            record['controller_sha256']!=sha(root/'controller_config.json') or
            record['geometry_policy']!=cfg['policy'] or
            record['base_world_sha256']!=sha(cfg['base_world']) or
            record['initial_image_sha256']!=sha(cfg['initial_image'])):
        raise ValueError('Unified workflow inputs or policy changed')
    current={str(p.relative_to(project)):sha(p) for p in source_paths(project)}
    if current!=record['sources']:
        raise ValueError('Harness source changed during run; preserve submitted jobs and use a new reviewed branch')
    return record
