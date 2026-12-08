"""Native input/output gate around the existing hash-bound H3 transport.

This does not replace agent authorization or generate input manifests. Call only
with a prepared case and an admitted worker; the existing transport retains its
uncertain-submission recovery and source/config/request identity checks.
"""
from pathlib import Path
from fractions import Fraction
from input_bundle import validate, video_info, sha
from native_worker_io import save


def run(root, number, worker, *, guide, memory=None):
    root = Path(root)
    folder = root / f't{number:03d}'
    arm = 'harness' if guide else 'baseline'
    if not guide and memory is not None:
        raise ValueError('Baseline cannot receive reference memory')
    if not (folder / 'input/manifest.json').is_file():
        raise ValueError('Existing authorized input manifest required')
    receipt = validate(folder / 'input', 'h3', arm)
    save(folder / 'native_input_validation.json', receipt)
    import harness_v1_lightx2v_run as transport
    previous = transport.WORKER
    try:
        transport.WORKER = worker
        result = transport.run_job(root, number, memory=memory, guide=guide)
    finally:
        transport.WORKER = previous
    video = folder / 'output/generated.mp4'
    observed = video_info(video)
    if (observed['frames'], Fraction(observed['fps_num'], observed['fps_den']), observed['size']) != (124, Fraction(24), [1344, 768]):
        raise ValueError('H3 delivered a non-native clock or canvas')
    if sha(video) != result['sha256']:
        raise ValueError('H3 output checksum differs from transport receipt')
    save(folder / 'native_output_validation.json', dict(decoded=observed,
        sha256=sha(video), transport_source_sha256=sha(transport.__file__),
        scope='Input binding and actual decoded H3 output; not action/geometry quality acceptance'))
    return result
