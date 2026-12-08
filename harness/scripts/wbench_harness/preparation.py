"""Bounded initial-role preparation, with one measured missing-mask repair."""
from pathlib import Path
from .prepare import compile_plan

def prepare(case,world,image,output,model,frames=124,depth=None,control=None):
    from world_harness.core import read,write,sha
    output=Path(output)
    first=output/'initial_attempt'
    try:
        plan=compile_plan(case,world,image,first,model,frames)
        task=first
    except ValueError:
        decision=first/'subject_selection/decision.json'
        # Only explicit semantic missing-support decisions permit a repair.
        # Transport failures/hash violations are not missing masks.
        if not decision.exists() or read(decision)['selection']['ready'] or depth is None or control is None:raise
        from .missing_support import repair
        repaired=repair(case,world,image,depth,control,output/'missing_support',read(decision)['selection'])
        task=output/'after_mask_repair'
        plan=compile_plan(case,repaired,image,task,model,frames)
    result=dict(task=str(task.resolve()),plan_sha256=sha(task/'actor_plan.json'),version='wbench_motion_roles_v2_candidate',generation_started=False)
    write(output/'prepared.json',result);return result
