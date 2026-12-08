"""Run the shared hooks around an existing foreground model controller.

Controllers must configure with prepare_only=True and advance in this process.
The adapter intentionally refuses different task paths or legacy frame clocks;
it never changes the selected model transport, input frames or sample settings.
"""
import argparse
import inspect
import json
import runpy
import sys
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RELEASE/'scripts'), str(RELEASE/'far/scripts')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--controller', type=Path)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    from shared_harness_runtime import verify_release, install
    release = verify_release()
    if args.verify:
        print(json.dumps(dict(policy=release['policy'], verified=True)))
        return
    if args.config is None or args.controller is None:
        parser.error('Provide --config and --controller, or --verify')
    cfg = json.loads(args.config.read_text())
    from scene_harness import run, autonomous
    old_configure, old_advance = run.run, autonomous.run
    installed = False
    def configure(*pos, **kw):
        nonlocal installed
        call = inspect.signature(old_configure).bind(*pos, **kw)
        call.apply_defaults()
        if not call.arguments['prepare_only']:
            raise ValueError('Controller must keep live hooks in process: prepare_only=True')
        if Path(call.arguments['root']).resolve() != Path(cfg['root']).resolve():
            raise ValueError('Controller root differs from common runtime config')
        task = call.arguments['task_case']
        if task is None or Path(task).resolve() != Path(cfg['task_case']).resolve():
            raise ValueError('Controller must use the newly prepared task')
        if not installed:
            if getattr(__import__('scene_harness.live', fromlist=['prepare']).prepare, 'wbench_v6', False):
                raise ValueError('Controller installed a legacy actor; use shared runtime as sole actor installer')
            install(**cfg)
            installed = True
        return old_configure(*pos, **kw)
    def advance(root, through):
        if not installed:
            raise ValueError('Shared runtime was not installed before generation')
        return old_advance(root, through)
    run.run, autonomous.run = configure, advance
    sys.argv = [str(args.controller.resolve()), *args.arguments]
    try:
        runpy.run_path(str(args.controller.resolve()), run_name='__main__')
    finally:
        run.run, autonomous.run = old_configure, old_advance


if __name__ == '__main__':
    main()
