"""Explicit, recorded agent model changes without rewriting old experiment inputs."""
from pathlib import Path
from .core import read, sha, fingerprint

ALLOWED = {'gpt-6-astra': {'high'}, 'gpt-6.1-sol': {'medium'}, 'gpt-6-luna': {'medium', 'high'}}


def validate_model_record(record):
    model = record.get('requested_model')
    effort = record.get('reasoning_effort', 'high' if model == 'gpt-6-astra' else None)
    if model not in ALLOWED or effort not in ALLOWED[model]:
        raise ValueError('Unapproved visual agent model/effort')
    if model != 'gpt-6-astra':
        policy = record.get('agent_policy', {})
        if (policy.get('model') != model or policy.get('reasoning_effort') != effort
                or record.get('agent_policy_sha256') != fingerprint(policy)):
            raise ValueError('Missing explicit visual agent model policy')
    return model, effort


def find_policy(folder):
    folder = Path(folder).resolve()
    for parent in (folder, *folder.parents):
        path = parent/'agent_runtime_policy.json'
        if path.exists():
            policy = read(path)
            validate_model_record(dict(requested_model=policy['model'],
                reasoning_effort=policy['reasoning_effort'], agent_policy=policy,
                agent_policy_sha256=fingerprint(policy)))
            return path, policy
    return None, None


def selection(folder, default_model, default_effort):
    path, policy = find_policy(folder)
    if policy is None:
        return dict(requested_model=default_model, reasoning_effort=default_effort)
    policy = dict(policy)
    stage_efforts = policy.get('stage_reasoning_effort', {})
    for parent in (Path(folder), *Path(folder).parents):
        if parent.name in stage_efforts:
            policy.update(reasoning_effort=stage_efforts[parent.name], selected_stage=parent.name)
            break
    if policy['reasoning_effort'] not in ALLOWED[policy['model']]:
        raise ValueError('Unapproved visual agent stage effort')
    return dict(requested_model=policy['model'], reasoning_effort=policy['reasoning_effort'],
                agent_policy=policy, agent_policy_sha256=fingerprint(policy))


def runtime_config(config):
    """Only submission code changes; the frozen case configuration stays intact."""
    path, policy = find_policy(config['local_root'])
    if policy is None or not policy.get('source_root'):
        return config, None
    source = Path(policy['source_root'])
    manifest = Path(policy['source_manifest'])
    if sha(manifest) != policy['source_manifest_sha256']:
        raise ValueError('Agent rollout source manifest changed')
    for relative, digest in read(manifest).items():
        if sha(source/relative) != digest:
            raise ValueError('Agent rollout source file changed: '+relative)
    updated = dict(config, worker_script=str(source/'scripts/integrated_harness_worker.py'),
                   runtime_source_manifest=str(manifest),
                   runtime_source_manifest_sha256=sha(manifest))
    return updated, dict(policy=str(path), policy_sha256=sha(path),
                         requested_model=policy['model'], reasoning_effort=policy['reasoning_effort'],
                         original_config_agent_model=config.get('agent_model'),
                         source_manifest_sha256=sha(manifest))
