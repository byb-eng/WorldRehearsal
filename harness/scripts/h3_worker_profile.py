"""Explicit, auditable deployment locations for the repaired two-GPU H3 engine."""
from pathlib import Path
import json
import shlex

ALLOWED = {'gpu5090_1016', 'gpu5090_1017', 'lyg0244', 'lyg0203', 'yangbo4', 'yangbo5'}


def load(path):
    profile = json.loads(Path(path).read_text())
    assert profile['host'] in ALLOWED, 'Host is not in the authorized generation fleet'
    assert profile['gpus'] in [[0, 1], [2, 3], [4, 5], [6, 7]]
    for key in ['ssh_config', 'runtime_root', 'env_file', 'python', 'model',
                'jobs_root', 'lock', 'adaln_cache_dir']:
        assert Path(profile[key]).is_absolute(), key
    assert profile['pythonpath'] and all(Path(p).is_absolute() for p in profile['pythonpath'])
    return profile


def shell_prefix(profile, remote):
    quote = shlex.quote
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail',
             'source ' + quote(profile['env_file']),
             'export CUDA_VISIBLE_DEVICES=' + quote(','.join(map(str, profile['gpus']))),
             'export PYTHONPATH=' + quote(':'.join([str(remote), *profile['pythonpath']]))]
    if not profile.get('resident'):
        lines += ['exec 9>' + quote(profile['lock']), 'flock 9']
    return '\n'.join(lines) + '\n'
