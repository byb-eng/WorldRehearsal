"""Verify the isolated pixel runtime and live process without loading a model."""
from pathlib import Path

from .core import read, sha, verify_files


def verify_bundle(bundle):
    bundle = Path(bundle)
    setup = read(bundle / 'prepared.json')
    verify_files(bundle, setup['files_sha256'])
    probes = setup['startup_probes']
    if (setup['status'] != 'isolated_pixel_runtime_prepared_and_startup_import_verified'
            or [p['enabled'] for p in probes] != [False, True]):
        raise ValueError('Pixel bundle lacks both startup checks')
    for probe in probes:
        log = bundle / f'evidence/startup_enabled_{int(probe["enabled"])}.log'
        if (not probe['passed'] or probe['exit_code'] != 0 or sha(log) != probe['log_sha256']
                or 'PIXEL_BOOTSTRAP_OK ' not in log.read_text()):
            raise ValueError('Pixel startup evidence changed or failed')
    tests = read(bundle / 'evidence/runtime_tests.json')
    if (tests['status'] != 'passed' or tests['exit_code'] != 0
            or tests['log_sha256'] != sha(bundle / 'evidence/runtime_tests.log')
            or sha(bundle / 'evidence/runtime_tests.json') != setup['runtime_tests_sha256']):
        raise ValueError('Pixel runtime test evidence differs')
    for name, digest in tests['source_sha256'].items():
        if name.startswith('h3_world_projection/') and sha(bundle / 'hooks' / name) != digest:
            raise ValueError('Worker hook differs from tested source')
    env = setup['environment']
    if env['H3_WORLD_PIXEL_PROJECTION_ENABLE'] != '1' or env['H3_WORLD_PROJECTION_ENABLE'] != '0':
        raise ValueError('Require isolated pixel hook without cell hook')
    return setup


def verify_worker(worker, bundle, proc_root=Path('/proc')):
    worker, bundle = Path(worker), Path(bundle)
    setup = verify_bundle(bundle)
    spec, launch = read(worker / 'launch_spec.json'), read(worker / 'launch.json')
    tp=spec['tensor_parallel_size']
    if (launch['launch_spec_sha256'] != sha(worker / 'launch_spec.json')
            or spec['bundle'] != str(bundle) or spec['bundle_prepared_sha256'] != sha(bundle / 'prepared.json')
            or not spec['original_weights'] or tp not in (2,4)):
        raise ValueError('Pixel worker launch binding differs')
    if tp==2:
        verify_files(worker / 'launcher_source', spec['source_files_sha256'])
    else:
        acceptance=read(worker/'rollout_enablement.json')
        if acceptance['launch_sha256']!=sha(worker/'launch.json') or acceptance['launch_spec_sha256']!=sha(worker/'launch_spec.json'):
            raise ValueError('TP4 enablement belongs to another launch')
        verify_files(Path('/'),acceptance['evidence_sha256'])
        guide=read(acceptance['guide_audit']);pixel=read(acceptance['pixel_audit'])
        if (guide.get('passed') is not True or guide.get('guide_requested') is not True
                or pixel.get('passed') is not True or len(pixel.get('executing_pids',[]))!=4):
            raise ValueError('TP4 lacks positive guide and four-rank sampling evidence')
    process = Path(proc_root) / str(launch['pid'])
    stat = (process / 'stat').read_text().rsplit(')', 1)[1].split()
    command = [v.decode() for v in (process / 'cmdline').read_bytes().split(b'\0') if v]
    environment = dict(v.split('=', 1) for v in (process / 'environ').read_bytes().decode().split('\0') if '=' in v)
    if stat[0] == 'Z' or stat[19] != launch['start_ticks'] or command != spec['command']:
        raise ValueError('Pixel process exited or changed identity')
    if any(environment.get(k) != v for k, v in spec['environment'].items()):
        raise ValueError('Live pixel worker environment differs')
    for key, value in dict(H3_WORLD_PIXEL_PROJECTION_ENABLE='1', H3_WORLD_PROJECTION_ENABLE='0',
                          H3_SHORT_WINDOW_ENABLE='1', H3_MEMORY_HOOK='1').items():
        if environment.get(key) != value:
            raise ValueError('Required isolated pixel hook configuration differs')
    if (environment.get('PYTHONPATH') != str(bundle / 'hooks')
            or environment.get('H3_WORLD_PROJECTION_ROOT') != setup['environment']['H3_WORLD_PROJECTION_ROOT']
            or environment.get('CUDA_VISIBLE_DEVICES') != ','.join(map(str, spec['gpu_ids']))):
        raise ValueError('Pixel worker paths or devices differ')
    for key in ('H3_ROBOT_ALIGNMENT_ENABLE', 'H3_LATENCY_HOOK', 'H3_FUSION_HOOK', 'H3_SEMANTIC_HOOK'):
        if environment.get(key) not in (None, '', '0'):
            raise ValueError('Unrelated experiment enabled')
    if ('--enable-diffusion-step-execution' in command
            or command[command.index('--host')+1] != '127.0.0.1'
            or int(command[command.index('--port')+1]) != spec['port']):
        raise ValueError('Pixel worker needs bound loopback request-mode execution')
    if tp==4:
        for flag in ('--num-gpus','--tensor-parallel-size','--text-encoder-tp-size','--vae-patch-parallel-size'):
            if int(command[command.index(flag)+1])!=tp:raise ValueError('Parallel group sizes differ')
        if len(spec['gpu_ids'])!=tp or len(set(spec['gpu_ids']))!=tp:
            raise ValueError('GPU allocation differs from tensor parallel size')
    result=dict(pid=launch['pid'], port=spec['port'], start_ticks=launch['start_ticks'],
                launch_sha256=sha(worker / 'launch.json'), bundle_prepared_sha256=sha(bundle / 'prepared.json'),
                live_configuration_verified=True, gpu_generation_verified=False)
    if tp==4:result.update(tensor_parallel_size=4,enablement_sha256=sha(worker/'rollout_enablement.json'))
    return result
