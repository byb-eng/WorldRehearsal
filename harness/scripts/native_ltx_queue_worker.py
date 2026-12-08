"""One GPU, one episode lease, sequential feedback; pipeline cached across jobs."""
import argparse,os,json,time,subprocess,shlex,sys,hashlib,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--remote-root',required=True);p.add_argument('--allow-idle-resident',action='store_true');p.add_argument('--one-episode',action='store_true');a=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for k in list(os.environ):
 if k.startswith(('H3_','VLLM_')):os.environ.pop(k)
ROOT=Path('/mnt/users/yangbo/inductiveWM');CACHE=ROOT/'.cache/ltx25_a100';LOCAL=Path('/tmp')/Path(a.remote_root).name/f'gpu{a.gpu}';LOCAL.mkdir(parents=True,exist_ok=True)
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-p','1017','root@47.107.113.47'];SCP=['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=10','-P','1017']
MUX=['-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath=/tmp/native_ltx_worker_mux_%C']
SSH[1:1]=MUX;SCP[1:1]=MUX
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2))
def transfer(argv,timeout,check=True):
 delay=2
 while True:
  try:
   result=subprocess.run(argv,capture_output=True,text=True,timeout=timeout)
   if result.returncode==255 or (argv[0]=='scp' and result.returncode!=0):
    raise ConnectionError(result.stderr[-1500:])
   if check:result.check_returncode()
   return result
  except (subprocess.TimeoutExpired,ConnectionError) as exc:
   print('TRANSPORT_RETRY',repr(exc),'delay',delay,flush=True)
   time.sleep(delay);delay=min(delay*2,30)
def remote(cmd,check=True):return transfer(SSH+[cmd],30,check)
def fetch(src,dst):transfer(SCP+['root@47.107.113.47:'+src,str(dst)],120)
def put(src,dst):
 # Publish completion receipts only after their bytes are fully transferred.
 temporary=dst+'.upload-'+str(os.getpid())
 transfer(SCP+[str(src),'root@47.107.113.47:'+temporary],120)
 remote('mv -f '+shlex.quote(temporary)+' '+shlex.quote(dst))
mem,util=map(int,subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
if util or (mem>200 and not a.allow_idle_resident) or (a.allow_idle_resident and free<50000):raise RuntimeError('Selected GPU lacks idle capacity')
import ltx_pipelines.ic_lora as pipe
from ltx_core.loader.registry import ModelRegistry
registry=ModelRegistry(cache_weights=True,cache_models=True);cached=None;original=pipe.ICLoraPipeline
# The official pipeline and registry persist; weight placement still uses CPU offload.
def factory(**kw):
 global cached
 if cached is None:cached=original(**kw,registry=registry)
 return cached
pipe.ICLoraPipeline=factory
ref0=pipe.reference_video_conditionings_for_chunk;calls=[]
def ref_audit(*args,**kw):
 out=ref0(*args,**kw);calls.append(dict(input_videos=len(kw.get('video_conditioning',[])),output_items=len(out)));return out
pipe.reference_video_conditionings_for_chunk=ref_audit
names={'transformer':'diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors','text-encoder':'text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors','video-vae':'vae/ltx-2.5-video-vae-bf16.safetensors','audio-vae':'vae/ltx-2.5-audio-vae-bf16.safetensors','spatial-upsampler':'latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors'}
write(LOCAL/'worker.json',dict(status='ready',pid=os.getpid(),gpu=a.gpu,pipeline_cache=True,weights_cache=True,gpu_residency='CPU offload; not all weights permanently on GPU'))
seen=set();idle=time.monotonic()+7200
while time.monotonic()<idle:
 dispatch=json.loads(remote('cat '+shlex.quote(a.remote_root+'/dispatch.json')).stdout)
 found=False
 for task in dispatch['tasks']:
  if not task['ready'] or task['id'] in seen:continue
  episode=a.remote_root+'/'+task['id']
  claim=remote('mkdir '+shlex.quote(episode+'/worker.claim'),False)
  if claim.returncode:continue
  found=True;seen.add(task['id']);local=LOCAL/task['id'];local.mkdir(exist_ok=True)
  write(local/'owner.json',dict(pid=os.getpid(),gpu=a.gpu,host=__import__('socket').gethostname()));put(local/'owner.json',episode+'/worker.claim/owner.json')
  if task.get('launch_on_claim'):
   remote('python /mnt/workspace/vla_evaluator_v1/action_reference_v10/source/start_native_ltx_claimed.py '+shlex.quote(episode))
  job_index=0
  try:
   while True:
    base=episode+'/requests/'+f'{job_index:06d}';present=remote('test -f '+shlex.quote(base+'/request.json'),False)
    if present.returncode:
     ended=remote('test -f '+shlex.quote(episode+'/physics/summary.json')+' -o -f '+shlex.quote(episode+'/physics/failure.json'),False)
     if ended.returncode==0:break
     time.sleep(3);continue
    d=local/f'{job_index:06d}';d.mkdir(exist_ok=True)
    for name in ['request.json','initial.png','reference.mp4']:fetch(base+'/'+name,d/name)
    req=json.loads((d/'request.json').read_text());assert sha(d/'initial.png')==req['initial_sha256'] and sha(d/'reference.mp4')==req['reference_sha256']
    args=['native_ltx_resident']
    for key,name in names.items():args+=['--'+key+'-path',str(CACHE/'models'/name)]
    args+=['--lora',str(CACHE/'models/loras/layout-to-render/ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors'),'1.0','--stage-2-ic-lora',
     '--image',str(d/'initial.png'),'0','1.0','--prompt',req['prompt'],'--width',str(req['width']),'--height',str(req['height']),
     '--num-frames',str(req['frames']),'--frame-rate','24','--seed','17','--offload','cpu','--output-path',str(d/'generated.mp4'),'--video-conditioning',str(d/'reference.mp4'),'1.0']
    sys.argv=args;calls.clear();started=time.monotonic();write(d/'started.json',dict(argv=args,pid=os.getpid(),gpu=a.gpu,request_sha256=sha(d/'request.json')));put(d/'started.json',base+'/started.json')
    pipe.main()
    import av
    from av.video.reformatter import Interpolation
    flags=Interpolation.BILINEAR|Interpolation.ACCURATE_RND|Interpolation.FULL_CHR_H_INT
    with av.open(str(d/'generated.mp4')) as video:frames=[f.to_image(interpolation=flags) for f in video.decode(video=0)]
    assert len(frames)==req['frames'] and frames[0].size==(req['width'],req['height'])
    assert calls and all(c['input_videos']==1 and c['output_items']>0 for c in calls)
    frames[req['valid_future']].save(d/'feedback.png')
    write(d/'result.json',dict(status='completed',request_sha256=sha(d/'request.json'),generated_sha256=sha(d/'generated.mp4'),feedback_sha256=sha(d/'feedback.png'),
      feedback_index=req['valid_future'],frames=len(frames),reference_calls=calls,elapsed_s=time.monotonic()-started,pipeline_object_id=id(cached),worker_pid=os.getpid(),gpu=a.gpu))
    for name in ['generated.mp4','feedback.png','result.json']:put(d/name,base+'/'+name)
    print('LTX_CLOSED_LOOP_JOB_COMPLETE',task['id'],job_index,flush=True);job_index+=1
  except Exception as exc:
   write(local/'error.json',dict(error=repr(exc),traceback=traceback.format_exc()));put(local/'error.json',base+'/error.json');print('EPISODE_FAILED',task['id'],repr(exc),flush=True)
  idle=time.monotonic()+7200
  if a.one_episode:sys.exit(0)
 if not found:time.sleep(5)
