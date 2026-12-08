"""Isolated native-clock candidate resident. Not deployed or auto-started.

Requires a dedicated WORLDMARK_LTX_QUEUE and imported worldmark_ltx_common
configuration for its own batch. Use only new validated native input bundles.
Retains original pipeline residency and memory admission; no output trimming.
"""
import argparse,os,time,json,sys,traceback,fcntl,subprocess,shutil,hashlib,socket
from pathlib import Path
from worldmark_ltx_common import *
from input_bundle import validate as validate_native_input
from native_delivery import deliver as deliver_native

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
 assert a.gpu in range(8)
 os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 lock=open(f'/tmp/worldmark_ltx25_gpu{a.gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=BATCH/'workers'/f'{socket.gethostname()}_gpu{a.gpu}.json';save(state,dict(status='loading_imports',pid=os.getpid(),gpu=a.gpu,host=socket.gethostname(),at=time.time()))
 # Same minimal no-reference CLI adaptation used by the accepted LTX pilot.
 original_arg=argparse.ArgumentParser.add_argument
 def add_argument(self,*args,**kwargs):
  if args==('--video-conditioning',):kwargs.update(required=False,default=[])
  return original_arg(self,*args,**kwargs)
 argparse.ArgumentParser.add_argument=add_argument
 import ltx_pipelines.ic_lora as pipe
 from ltx_safe_registry import SafeModelRegistry
 registry=SafeModelRegistry(cache_weights=True,cache_models=True);cached=None;identity=None;original=pipe.ICLoraPipeline
 def factory(**kw):
  nonlocal cached,identity
  if cached is None:identity=dict(kw);cached=original(**kw,registry=registry)
  elif kw!=identity:raise ValueError('Resident pipeline configuration changed')
  return cached
 pipe.ICLoraPipeline=factory
 calls=[];native_ref=pipe.reference_video_conditionings_for_chunk
 def reference(*args,**kwargs):
  value=native_ref(*args,**kwargs);calls.append(dict(input_videos=len(kwargs.get('video_conditioning',[])),items=len(value)));return value
 pipe.reference_video_conditionings_for_chunk=reference
 names={'transformer':'diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors','text-encoder':'text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors','video-vae':'vae/ltx-2.5-video-vae-bf16.safetensors','audio-vae':'vae/ltx-2.5-audio-vae-bf16.safetensors','spatial-upsampler':'latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'}
 assets=read(CACHE/'models/research_verified.json');assert assets['verified']
 for row in assets['files']:assert (CACHE/'models'/row['path']).stat().st_size==row['bytes']
 completed=0
 while True:
  save(state,dict(status='idle',pid=os.getpid(),gpu=a.gpu,completed=completed,pipeline_id=id(cached) if cached else None,at=time.time()))
  found=False
  for folder in sorted(Path(os.environ['WORLDMARK_LTX_QUEUE']).iterdir(),key=lambda x:x.stat().st_mtime):
   if not (folder/'request.json').exists() or (folder/'complete.json').exists() or (folder/'failure.json').exists():continue
   # Wait before claiming if another workload occupies this GPU. The resident
   # pipeline needs additional peak memory; cold loading needs more headroom.
   import torch
   free_bytes,total_bytes=torch.cuda.mem_get_info()
   required_bytes=(24 if cached is not None else 48)*1024**3
   if free_bytes<required_bytes:
    save(state,dict(status='waiting_for_memory',pid=os.getpid(),gpu=a.gpu,free_bytes=free_bytes,required_bytes=required_bytes,at=time.time()))
    time.sleep(5);found=True;break
   try:(folder/'claim').mkdir()
   except FileExistsError:continue
   found=True;req=read(folder/'request.json');save(folder/'claim/owner.json',dict(pid=os.getpid(),gpu=a.gpu,host=socket.gethostname(),at=time.time()))
   try:
    for name,h in req['files_sha256'].items():assert sha(Path(req['inputs'])/name)==h
    input_validation=validate_native_input(req['inputs'],'ltx',req['arm'])
    save(folder/'native_input_validation.json',input_validation)
    source=Path(req['inputs']);scratch=Path('/tmp')/BATCH.name/f'gpu{a.gpu}'/folder.name;scratch.mkdir(parents=True,exist_ok=True)
    assert not (scratch/'native_generated.mp4').exists(), 'Preserve prior generation; never resubmit'
    args=['ltx_worldmark_resident']
    for key,name in names.items():args+=['--'+key+'-path',str(CACHE/'models'/name)]
    args+=['--lora',str(CACHE/'models/loras/layout-to-render/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors'),'1.0','--stage-2-ic-lora','--image',str(source/'initial.png'),'0','1.0','--prompt',(source/'prompt.txt').read_text().strip(),'--width','1344','--height','768','--num-frames','129','--frame-rate','24','--seed','42','--offload','cpu','--output-path',str(scratch/'native_generated.mp4')]
    if req['arm']=='harness':args+=['--video-conditioning',str(source/'reference.mp4'),'1.0']
    save(folder/'started.json',dict(pid=os.getpid(),gpu=a.gpu,argv=args,at=time.time(),model_reused=cached is not None,source_sha256=sha(pipe.__file__)))
    save(state,dict(status='generating',job=folder.name,pid=os.getpid(),gpu=a.gpu,completed=completed,at=time.time()))
    calls.clear();sys.argv=args;started=time.monotonic();pipe.main();elapsed=time.monotonic()-started
    assert all(v is not None for sd in registry._state_dicts.values() for v in sd.sd.values()), 'Consumed cached weights detected'
    assert calls and all(c['input_videos']==int(req['arm']=='harness') for c in calls)
    if req['arm']=='harness':assert all(c['items']>0 for c in calls)
    else:assert all(c['items']==0 for c in calls)
    output=Path(req['output'])
    native=deliver_native(scratch/'native_generated.mp4',output,'ltx')
    receipt=dict(native,cache_policy='independent_dictionary_leases_shared_tensors_v1',retained_weight_maps=len(registry._state_dicts),cached_weight_entries_intact=True,status='complete',arm=req['arm'],seed=42,seconds=elapsed,worker_pid=os.getpid(),gpu=a.gpu,pipeline_id=id(cached),sequence=completed+1,reference_calls=list(calls),automatic_retry=False,baseline_definition='same Layout-to-Render checkpoint and LoRA, initial image/text only, no reference video',at=time.time())
    save(output/'complete.json',receipt);save(folder/'complete.json',receipt);completed+=1
    shutil.rmtree(scratch)
    print('COMPLETE',folder.name,elapsed,flush=True)
   except BaseException:
    error=dict(status='failed',job=folder.name,error=traceback.format_exc(),at=time.time(),automatic_retry=False)
    save(folder/'failure.json',error);save(state,error);raise
   break
  if not found:time.sleep(2)
if __name__=='__main__':main()
