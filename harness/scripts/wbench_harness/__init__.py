"""WBench task/actor extension for the existing persistent-world harness."""

VERSION = 'wbench_navi_actor_world_v1'


def install(actor_plan_path, model):
    """Call after the backend adapter, before autonomous.run in this process."""
    from .v6_runtime import install as runtime
    return runtime(actor_plan_path, model)


def prepare(case, world, image, output, model, frames=124, fps=24):
    from .prepare import compile_plan
    return compile_plan(case, world, image, output, model, frames, fps)
