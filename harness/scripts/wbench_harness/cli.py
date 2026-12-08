"""WBench extension entry: prepare input worlds, verify release, render previews.

Generation backends call install(actor_plan_path, model) AFTER their own model
adapter, BEFORE scene_harness.autonomous.run, in the same controller process.
An unmodified detached scene_harness launcher will not inherit Python hooks.
"""
import argparse
import hashlib
import json
from pathlib import Path


def verify(release):
    release=Path(release);manifest=json.loads((release/'release.json').read_text())
    for name,digest in manifest['sources'].items():
        if hashlib.sha256((release/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Release source changed: '+name)
    root=next(p for p in release.parents if (p/'vendor/WBench').is_dir())
    base=root/manifest['base_release']
    if hashlib.sha256(base.read_bytes()).hexdigest()!=manifest['base_release_sha256']:
        raise ValueError('Base harness release changed')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['verify','prepare'])
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--case',type=Path);p.add_argument('--world',type=Path)
    p.add_argument('--image',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--model',choices=['ltx','wan','h3']);p.add_argument('--frames',type=int,default=124)
    p.add_argument('--depth',type=Path);p.add_argument('--control',type=Path)
    a=p.parse_args();manifest=verify(a.release)
    if a.mode=='verify':print(json.dumps(manifest,ensure_ascii=False,indent=2));return
    if any(v is None for v in (a.case,a.world,a.image,a.output,a.model)):p.error('prepare needs --case --world --image --output --model')
    if not manifest.get('generation_ready',False):
        raise ValueError('Candidate is not ready for generation: '+manifest['blocking_validation'])
    from .preparation import prepare
    result=prepare(json.loads(a.case.read_text()),json.loads(a.world.read_text()),a.image,a.output,a.model,a.frames,
        depth=a.depth,control=json.loads(a.control.read_text()) if a.control else None)
    print(json.dumps(result))


if __name__=='__main__':main()
