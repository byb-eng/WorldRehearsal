"""Wrap an existing foreground controller without replacing its model backend."""
import functools
import inspect
import runpy
import sys
from pathlib import Path
from far_agent import read
from far_runtime import install

def run_entry(path,arguments):
    from scene_harness import autonomous,run
    original_advance=autonomous.run;original_configure=run.run;installed=set()
    @functools.wraps(original_configure)
    def configure(*args,**kwargs):
        bound=inspect.signature(original_configure).bind(*args,**kwargs);bound.apply_defaults()
        if not bound.arguments.get('prepare_only'):
            raise ValueError('Use a foreground model controller with prepare_only=True then autonomous.run; detached children would lose reference hooks')
        return original_configure(*args,**kwargs)
    @functools.wraps(original_advance)
    def advance(root,through):
        root=Path(root).resolve()
        if root not in installed:
            if installed:raise ValueError('One configured case per controller process; use separate processes for other cases')
            cfg=read(root/'controller_config.json')
            install(root,cfg['task_case']);installed.add(root)
        return original_advance(root,through)
    run.run=configure;autonomous.run=advance
    original_argv=sys.argv[:]
    try:
        sys.argv=[str(Path(path).resolve()),*arguments]
        return runpy.run_path(str(Path(path).resolve()),run_name='__main__')
    finally:
        sys.argv=original_argv
        run.run=original_configure;autonomous.run=original_advance
