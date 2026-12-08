"""Batch semantic queries per image; reuse verified raw masks across scene replays."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from world_harness.core import read,write,sha,fingerprint,freeze_copy
from append_only_v2.segment_observation import segment


def cache_root(config):
    return Path(config.get('sam_cache',str(Path(config['root'])/'controller/sam')))


def extract(batch,target,image,query):
    """Materialize a query cache from actual batch outputs, retaining provenance."""
    batch=Path(batch);target=Path(target)
    request=read(batch/'request.json');report=read(batch/'segmentation_new.json')
    if request['initial_sha256']!=image['sha256'] or query not in request['queries']:
        raise ValueError('Batch image/query mismatch')
    rows=[row for row in report['queries'] if row['label']==query]
    if len(rows)!=1:raise ValueError('Batch query output missing or ambiguous')
    single=deepcopy(request);single['queries']=[query];single['query_variants']=[[query]]
    if (target/'request.json').exists() and read(target/'request.json')!=single:
        raise ValueError('Existing query cache request differs')
    for row in rows:
        for c in row['candidates']:
            if sha(batch/c['path'])!=c['sha256']:raise ValueError('Batch mask changed')
            freeze_copy(batch/c['path'],target/c['path'])
    write(target/'request.json',single);freeze_copy(batch/'initial.png',target/'initial.png')
    write(target/'segmentation_new.json',dict(report,queries=rows))
    write(target/'batch_source.json',dict(path=str(batch.resolve()),report_sha256=sha(batch/'segmentation_new.json'),
        request_sha256=sha(batch/'request.json'),query=query,new_gpu_invocation=False))
    write(target/'complete.json',dict(request_sha256=sha(target/'request.json'),
        segmentation_sha256=sha(target/'segmentation_new.json'),approved_for_world=False))


def prefetch(config,plan,out):
    images=read(Path(out)/'views.json')['images'];cache=cache_root(config);queries={}
    for op in plan['operations']:
        if op['representation']!='depth_surface':continue
        query=op.get('segmentation_queries',[op['description']])[0]
        for support in op['support']:
            i=support['view'];key=fingerprint(dict(image=images[i]['sha256'],query=query))[:24]
            if not (cache/key/'complete.json').exists():queries.setdefault(i,set()).add(query)
    for i,wanted in sorted(queries.items()):
        wanted=sorted(wanted);key=fingerprint(dict(image=images[i]['sha256'],queries=wanted))[:24]
        batch=cache/'batches'/key
        segment(SimpleNamespace(image=Path(images[i]['path']),output=batch,query=wanted,host=config['sam_host'],
            ssh_config=Path(config['ssh_config']),vlm_config=Path(config['vlm_config'])))
        for query in wanted:
            key=fingerprint(dict(image=images[i]['sha256'],query=query))[:24]
            extract(batch,cache/key,images[i],query)
