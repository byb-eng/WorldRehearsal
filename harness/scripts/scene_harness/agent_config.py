"""Explicit scene-agent routing, separate from the resident perception VLM."""
from copy import deepcopy
from pathlib import Path
from world_harness.core import write
from world_harness.agent_policy import find_policy,selection

DEFAULT=dict(policy='scene_harness_agent_v1',model='gpt-6-luna',reasoning_effort='medium',
    automatic_expensive_fallback=False,reason='Use Luna for scene-agent decisions; resident VLM handles perception.')


def ensure(root,source=None):
    root=Path(root).resolve()
    path,policy=find_policy(root)
    if policy is None:
        _,inherited=find_policy(source) if source is not None else (None,None)
        policy=deepcopy(inherited if inherited is not None else DEFAULT)
        path=root/'agent_runtime_policy.json';write(path,policy)
    # Verify the same routing mechanism used by the actual agent invocation.
    selection(root,DEFAULT['model'],DEFAULT['reasoning_effort'])
    return path
