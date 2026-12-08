"""Standalone H3/LTX controller for explicitly prepared new-run inputs.

Does not allocate GPUs or start services. Uses an admitted H3 worker or a supplied
native LTX resident queue. Preparation/contract production is a separate stage.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

RELEASE = Path(__file__).resolve().parents[1]
PROJECT = RELEASE.parents[1]
sys.path[:0] = [str(RELEASE/'scripts'), str(RELEASE/'far/scripts')]


def native_ltx(root, number, queue):
    import numpy as np
    from PIL import Image
    from world_harness.core import read, write, sha, freeze_copy, fingerprint
    from model_input_adapter import validate_short
    from input_bundle import validate
    from model_contracts import clock
    folder = Path(root)/f't{number:03d}'
    source, target = folder/'input', folder/'native_ltx_input'
    plan = read(folder/'plan.json')
    if plan['frames'] != 129 or plan['fps'] != 24:
        raise ValueError('Native LTX requires 129 reference frames at 24 FPS')
    if Image.open(source/'initial.png').size != (1344,768):
        raise ValueError('Prepared task needs the native RGB canvas; no implicit crop')
    for name in ('initial.png','reference.mp4'):
        freeze_copy(source/name, target/name)
    text = validate_short((source/'prompt.txt').read_text())
    p = target/'prompt.txt'
    if p.exists() and p.read_text() != text:
        raise ValueError('Frozen LTX prompt changed')
    p.write_text(text)
    camera = target/'camera.npz'
    values = dict(c2w=np.asarray(plan['cameras']), intrinsic=np.asarray(plan['reference_intrinsic']),
                  source_intrinsic=np.asarray(plan['reference_intrinsic']), pixel_affine=np.eye(3),
                  times=clock('ltx').times())
    if camera.exists():
        with np.load(camera) as saved:
            if any(not np.array_equal(saved[k],v) for k,v in values.items()):
                raise ValueError('Frozen LTX camera changed')
    else:
        np.savez_compressed(camera, **values)
    gate = validate(target, 'ltx', 'harness')
    job_id = fingerprint(dict(root=str(Path(root).resolve()), number=number,
                              files=gate['files_sha256'], seed=42))
    job = Path(queue)/job_id
    request = dict(arm='harness', inputs=str(target.resolve()), output=str((folder/'output').resolve()),
                   files_sha256=gate['files_sha256'], seed=42)
    if (job/'request.json').exists() and read(job/'request.json') != request:
        raise ValueError('Durable LTX job identity changed')
    if not (job/'request.json').exists():
        job.mkdir(parents=True,exist_ok=True)
        pending = job/'request.pending.json'
        write(pending, request)
        pending.replace(job/'request.json')
    write(folder/'output/job.json', dict(id=job_id, queue=str(job), seed=42))
    deadline = time.monotonic()+3600
    while not (job/'complete.json').exists():
        if (job/'failure.json').exists():
            raise RuntimeError('Resident failed; preserve job without resubmission: '+str(job))
        if time.monotonic()>deadline:
            raise TimeoutError('Job still pending; resume this same run/job: '+str(job))
        time.sleep(2)
    result = read(job/'complete.json')
    if result['sha256'] != sha(folder/'output/generated.mp4') or result['seed'] != 42:
        raise ValueError('Native delivery identity mismatch')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    from world_harness.core import read, write
    cfg = read(args.config)
    root = Path(cfg['root']).resolve(); root.mkdir(parents=True,exist_ok=True)
    lock = (root/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    from shared_harness_runtime import install, verify_release
    verify_release()
    for name in ('harness_completed_timeout_fix','harness_guard_context_fix',
                 'harness_sam_admission_fix','harness_agent_contract_fix','wbench_observation_repair'):
        __import__(name).install()
    model = cfg['model']; task = Path(cfg['task_case']).resolve()
    expected = {'h3':124,'ltx':129,'nano':121,'wan22':129,'wan13':81}[model]
    segments = read(task/'config.json')['segments']
    if any(len(s['cameras']) != expected for s in segments):
        raise ValueError('Prepared camera clock differs from the selected native backend')
    control = read(cfg['controller_template'])
    for name in ('generation_host','sam_host','geometry_host'):
        if control[name] in ('lyg0241','lyg0270','lyg0169'):
            raise ValueError('Retired host: '+control[name])
    control['generation_backend'] = model+' shared candidate, seed42'
    if model == 'h3':
        import shared_h3_transport as backend
        from h3_worker_profile import load
        backend.WORKER = load(cfg['worker_profile'])
        if backend.WORKER['deployment_status'] != 'admitted':
            raise ValueError('H3 worker is not admitted')
        control['generation_host'] = backend.WORKER['host']
        from h3_wbench_schema_compat import install as schema
        schema()
    else:
        queue = Path(cfg['native_ltx_queue'] if model=='ltx' else cfg['native_nano_service']).resolve()
        if not queue.is_dir():
            raise ValueError('Provide an existing native resident queue; this controller does not launch workers')
    install(root, task, model, perspective=cfg['perspective'], actor_plan=cfg.get('actor_plan'),
            foreground=cfg.get('foreground'), far_settings=cfg.get('far_settings'))
    from scene_harness import remote_generation, fresh, workflow, live, autonomous
    def transfer(r,n,c):
        plan,memory = live.authorize(r,n,c['generation_worker'])
        from historical_image_policy import reject_generation_memory
        reject_generation_memory(memory)
        if plan['frames'] != expected:
            raise ValueError('Submitted frame count changed')
        if model=='h3':return backend.run_job(r,n,memory=memory,guide=True)
        if model in ('nano','wan22','wan13'):
            from pilot_transport import run
            return run(r,n,queue,model)
        return native_ltx(r,n,queue)
    remote_generation.run = transfer
    frozen = root/'shared_controller_template.json'
    if frozen.exists() and read(frozen) != control:
        raise ValueError('Controller template changed on resume')
    write(frozen,control)
    if not (root/'config.json').exists():
        fresh.configure(task,frozen,root)
    else:
        existing = read(root/'controller_config.json')
        if Path(existing['task_case']).resolve()!=task or not fresh.is_fresh(root):
            raise ValueError('Resume is not this fresh run')
    workflow.bind(root)
    if args.prepare_only:
        print(json.dumps(dict(status='configured',root=str(root),generation_submitted=False)))
        return
    result = autonomous.run(root,cfg.get('through',len(segments)))
    write(root/'controller_result.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    main()
