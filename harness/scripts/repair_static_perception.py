"""Execute visual-agent missing-structure proposals with SAM3; reuse frozen VGGT.

Produces a new perception version. The original masks/depth and running queues
remain untouched. New masks require another visual selection, never auto-pass.
"""
import argparse, io, json, os, re, shlex, subprocess, tarfile
from pathlib import Path
from world_harness.core import read, write, sha, freeze_copy, verify_files

REMOTE_CODE = '''
import json,sys,time,gc
from pathlib import Path
import numpy as np
from PIL import Image
import torch
root=Path(sys.argv[1]);r=json.loads((root/'request.json').read_text())
sys.path.insert(0,r['loader_root']);import memobench_ors_worker as loader
loader.OUT=root/'sam_backend';(loader.OUT/'deployment').mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(0)
processor=loader.load_processor();processor.set_confidence_threshold(.15)
image=Image.open(root/'initial.png').convert('RGB');records=[];(root/'masks').mkdir(exist_ok=True)
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 state=processor.set_image(image)
 for qi,description in enumerate(r['queries']):
  key=r.get('query_prefix','static_repair_')+str(qi);cs=[]
  for pi,prompt in enumerate(r['query_variants'][qi]):
   processor.reset_all_prompts(state);state=processor.set_text_prompt(prompt,state)
   for j,(score,mask) in enumerate(zip(state['scores'].float().cpu().numpy(),state['masks'][:,0].cpu().numpy())):
    mask=mask>.5
    if not mask.any():continue
    name='masks/'+key+'_'+str(pi)+'_'+str(j)+'.png';path=root/name
    Image.fromarray(mask.astype('uint8')*255).save(path);y,x=np.nonzero(mask)
    import hashlib
    cs.append(dict(prompt=prompt,score=float(score),path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),area=float(mask.mean()),bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]))
  records.append(dict(id=key,label=description,role='object',prompts=r['query_variants'][qi],geometry_mode='depth_surface',candidates=sorted(cs,key=lambda c:-c['score'])))
  print(key,len(cs),flush=True)
(root/'segmentation_new.json').write_text(json.dumps(dict(queries=records)))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','raw-segmentation','selection','output','ssh-config'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--sam-python',default='/mnt/workspace/yangbo/memobench_eval/.venv-sam3/bin/python')
    p.add_argument('--sam-loader-root',default='/mnt/workspace/yangbo/memobench_eval')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source=a.source.resolve();pm=read(source/'perception.json');verify_files(source,pm['files_sha256'])
    queries=read(a.selection)['missing_static_queries']
    if not queries:raise ValueError('No agent proposals to execute')
    variants=[]
    for query in queries:
        # SAM's text encoder often fails on location-heavy noun phrases. Recall
        # alternatives remain explicit candidates subject to visual review.
        short=re.sub(r'\b(left|right|foreground|background|visible|near|far|surfaces?)\b','',query,flags=re.I)
        short=' '.join(short.split()).strip(' .')
        variants.append(list(dict.fromkeys([query,short or query])))
    req=dict(queries=queries,initial_sha256=sha(source/'initial.png'),loader_root=a.sam_loader_root,
        selection_sha256=sha(a.selection),source_sha256=sha(source/'perception.json'),
        query_prefix='repair_'+sha(a.selection)[:8]+'_',query_variants=variants,remote_code=REMOTE_CODE)
    if (out/'request.json').exists() and read(out/'request.json')!=req:raise ValueError('Repair request changed')
    write(out/'request.json',req)
    remote='/mnt/workspace/static_reference_repairs/'+sha(out/'request.json')[:20]
    ssh=['ssh','-T','-F',str(a.ssh_config),'-o','ConnectTimeout=15',a.host]
    if not (out/'segmentation_new.json').exists():
        # This small auxiliary SAM3 job uses the idle single-card node, never a
        # generation worker. Refuse to evict any existing GPU work.
        from world_harness.auxiliary_gpu import inspect
        vlm_config=os.environ.get('HARNESS_SAM_COLOCATION_CONFIG',os.environ.get('HARNESS_LOCAL_VLM_CONFIG'))
        vlm=read(vlm_config) if vlm_config else {}
        cohost=vlm.get('sam_cohost') if vlm.get('server_host')==a.host else None
        write(out/'gpu_admission.json',inspect(ssh,cohost))
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode='w') as tar:
            for name,data in [('request.json',json.dumps(req).encode()),('initial.png',(source/'initial.png').read_bytes()),('run.py',REMOTE_CODE.encode())]:
                info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
        subprocess.run(ssh+['mkdir -p '+shlex.quote(remote)+' && tar -xf - -C '+shlex.quote(remote)],input=buf.getvalue(),check=True)
        with (out/'sam.log').open('w') as log:
            subprocess.run(ssh+['CUDA_VISIBLE_DEVICES=0 '+shlex.quote(a.sam_python)+' '+shlex.quote(remote+'/run.py')+' '+shlex.quote(remote)],stdout=log,stderr=subprocess.STDOUT,check=True)
        pack=subprocess.check_output(ssh+['tar -cf - -C '+shlex.quote(remote)+' segmentation_new.json masks'])
        with tarfile.open(fileobj=io.BytesIO(pack)) as tar:tar.extractall(out,filter='data')
    for name in pm['files_sha256']:
        if name.startswith('masks/') or name in ('initial.png','source_image.png','depth.npz','depth_manifest.json','depth_preview.png'):
            freeze_copy(source/name,out/name)
    raw=read(a.raw_segmentation);new=read(out/'segmentation_new.json')
    for q in new['queries']:
        for c in q['candidates']:
            if sha(out/c['path'])!=c['sha256']:raise ValueError('SAM transfer hash mismatch')
    ids=[q['id'] for q in raw['queries']+new['queries']]
    if len(ids)!=len(set(ids)):raise ValueError('Use distinct repair versions for repeated queries')
    write(out/'segmentation.json',dict(raw,queries=raw['queries']+new['queries']))
    write(out/'perception.json',dict(pm,derived_from=str(source),repair_agent_sha256=sha(a.selection),
        files_sha256={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file() and f.name!='perception.json'}))
    print(out/'segmentation.json',flush=True)


if __name__=='__main__':
    import fcntl,hashlib,sys
    host=sys.argv[sys.argv.index('--host')+1]
    with open('/tmp/inductivewm_static_sam_'+hashlib.sha256(host.encode()).hexdigest()[:12]+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
