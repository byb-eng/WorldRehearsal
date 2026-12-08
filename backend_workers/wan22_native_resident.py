"""Isolated native-frame Wan2.2 candidate. Requires a NEW batch/runtime manifest."""
import argparse
from native_control import verify as verify_native_control
from native_delivery import deliver as deliver_native
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

ROOT=Path('/mnt/users/yangbo/inductiveWM')


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)


def run(base,gpu,host,models=None):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    lock=open(f'/tmp/worldmark_wan_gpu{gpu}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'],text=True).strip())
    if free<51200:raise RuntimeError(f'Insufficient free memory: {free}MiB; no other process stopped')
    worker_id=f'{host}_gpu{gpu}'
    state=base/'workers'/f'{worker_id}.json'
    runtime=read(base/'runtime_manifest.json')
    for name,digest in runtime['files_sha256'].items():
        assert sha(ROOT/name)==digest,'Runtime dependency changed: '+name
    save(state,dict(status='loading',pid=os.getpid(),gpu=gpu,worker_id=worker_id,host=socket.gethostname(),at=time.time()))
    sys.path.insert(0,str(ROOT/'.cache/wan22_control/deps'))
    sys.path.insert(0,str(ROOT/'vendor/VideoX-Fun'))
    import torch
    from omegaconf import OmegaConf
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer
    from videox_fun.models import AutoencoderKLWan3_8,Wan2_2Transformer3DModel,WanT5EncoderModel
    from videox_fun.pipeline import Wan2_2FunControlPipeline
    from videox_fun.utils import filter_kwargs,get_image_to_video_latent,get_video_to_video_latent,save_videos_grid
    from videox_fun.utils.utils import get_image_latent
    m=Path(models) if models else ROOT/'.cache/wan22_control/models'
    assert read(m/'verified.json')['verified']
    if models:
        receipt=read(m/'local_copy_verified.json')
        assert receipt['source_manifest_sha256']==sha(ROOT/'.cache/wan22_control/models/verified.json')
    c=OmegaConf.load(ROOT/'vendor/VideoX-Fun/config/wan2.2/wan_civitai_5b.yaml')
    tr=Wan2_2Transformer3DModel.from_pretrained(str(m),transformer_additional_kwargs=OmegaConf.to_container(c.transformer_additional_kwargs),low_cpu_mem_usage=True,torch_dtype=torch.bfloat16)
    vae=AutoencoderKLWan3_8.from_pretrained(str(m/'Wan2.2_VAE.pth'),additional_kwargs=OmegaConf.to_container(c.vae_kwargs)).to(torch.bfloat16)
    enc=WanT5EncoderModel.from_pretrained(str(m/'models_t5_umt5-xxl-enc-bf16.pth'),additional_kwargs=OmegaConf.to_container(c.text_encoder_kwargs),low_cpu_mem_usage=True,torch_dtype=torch.bfloat16).eval()
    tok=AutoTokenizer.from_pretrained(str(m/'google/umt5-xxl'),local_files_only=True)
    scheduler=FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,OmegaConf.to_container(c.scheduler_kwargs)))
    pipe=Wan2_2FunControlPipeline(transformer=tr,transformer_2=None,vae=vae,tokenizer=tok,text_encoder=enc,scheduler=scheduler).to('cuda')
    ref_calls=[]
    hook=tr.ref_conv.register_forward_hook(lambda module,args,out:ref_calls.append(dict(
        shape=list(args[0].shape),input_abs_mean=float(args[0].float().abs().mean().item()))))
    completed=0
    while not (base/'STOP_WORKERS').exists():
        save(state,dict(status='idle',pid=os.getpid(),gpu=gpu,worker_id=worker_id,completed=completed,at=time.time()))
        found=False
        for marker in sorted((base/'pending').glob('*.json')):
            folder=base/'requests'/marker.stem
            if not (folder/'request.json').exists():continue
            if any((folder/x).exists() for x in ['complete.json','failure.json']):
                marker.unlink(missing_ok=True);continue
            try:(folder/'claim').mkdir()
            except FileExistsError:continue
            found=True;save(folder/'claim/owner.json',dict(pid=os.getpid(),gpu=gpu,worker_id=worker_id,at=time.time()))
            try:
                req=read(folder/'request.json');src=Path(req['inputs']);out=Path(req['output']);out.mkdir(parents=True,exist_ok=True)
                assert sha(Path(__file__))==runtime['worker_sha256']
                assert req['seed']==42 and req['steps']==40 and req['cfg']==6 and req['shift']==5
                assert req['frames']==129 and req['valid_frames']==129 and req['fps']==24 and req['size']==[704,1280]
                assert req['mode'] in ['generic_rgb','none']
                assert (req['mode']=='generic_rgb')==(req['arm']=='harness')
                assert req['reference_image'] in ['none','initial']
                for name,digest in req['files_sha256'].items():assert sha(src/name)==digest,name
                import av
                if req['arm']=='harness':
                    with av.open(str(src/'control.mp4')) as cap:
                        assert sum(1 for _ in cap.decode(video=0))==req['frames']
                save(folder/'native_input_validation.json',verify_native_control(src,'wan22',req['arm']))
                size=req['size'];n=req['frames']
                init,mask,_=get_image_to_video_latent(str(src/'initial.png'),None,video_length=n,sample_size=size)
                control=None
                if req['arm']=='harness':control,*_=get_video_to_video_latent(str(src/'control.mp4'),video_length=n,sample_size=size,fps=req['fps'])
                ref=get_image_latent(str(src/'initial.png'),sample_size=size) if req['reference_image']=='initial' else None
                assert control is None or control.shape[2]==n
                assert bool(pipe.transformer.config.get('add_ref_conv',False))
                pipe.scheduler=FlowMatchEulerDiscreteScheduler.from_config(scheduler.config)
                ref_calls.clear()
                save(state,dict(status='generating',pid=os.getpid(),gpu=gpu,worker_id=worker_id,job=folder.name,at=time.time()))
                save(folder/'started.json',dict(pid=os.getpid(),gpu=gpu,worker_id=worker_id,request_sha256=sha(folder/'request.json'),
                     ref_image_shape=list(ref.shape) if ref is not None else None,control_shape=list(control.shape) if control is not None else None,at=time.time()))
                start=time.monotonic()
                with torch.inference_mode():
                    v=pipe((src/'prompt.txt').read_text(),negative_prompt=(src/'negative_prompt.txt').read_text(),
                        num_frames=n,height=size[0],width=size[1],generator=torch.Generator(device='cuda').manual_seed(42),
                        guidance_scale=req['cfg'],num_inference_steps=req['steps'],video=init,mask_video=mask,
                        control_video=control,control_camera_video=None,ref_image=ref,boundary=.875,shift=req['shift']).videos
                assert torch.isfinite(v).all() and v.shape[2]==n
                assert ref_calls
                assert (ref_calls[0]['input_abs_mean']>0)==(ref is not None)
                scratch=Path(tempfile.mkdtemp(prefix='wan_benchmark_'))
                save_videos_grid(v,str(scratch/'native_generated.mp4'),fps=req['fps'])
                delivery=deliver_native(scratch/'native_generated.mp4',scratch,'wan22')
                for p in scratch.iterdir():
                    tmp=out/(p.name+'.upload');shutil.copyfile(p,tmp);assert sha(tmp)==sha(p);tmp.replace(out/p.name)
                result=dict(status='complete',seed=42,frames=req['valid_frames'],native_frames=n,fps=req['fps'],size=size,native_size=size,
                    checkpoint='Wan2.2-Fun-5B-Control_original_BF16',steps=40,cfg=6,shift=5,
                    seconds=time.monotonic()-start,mode=req['mode'],arm=req['arm'],reference_image=req['reference_image'],control_supplied=control is not None,
                    ref_conv_first=ref_calls[0],ref_conv_calls=len(ref_calls),
                    sha256=sha(out/'generated.mp4'),video_sha256=sha(out/'generated.mp4'),request_sha256=sha(folder/'request.json'),
                    worker_sha256=sha(Path(__file__)),pid=os.getpid(),gpu=gpu,worker_id=worker_id,at=time.time())
                result.update(delivery)
                save(out/'complete.json',result);save(folder/'complete.json',result);marker.unlink(missing_ok=True)
                shutil.rmtree(scratch);del v,init,mask,control,ref;completed+=1
                print('COMPLETE',folder.name,result['seconds'],flush=True)
            except BaseException:
                result=dict(status='failed',pid=os.getpid(),gpu=gpu,worker_id=worker_id,error=traceback.format_exc(),at=time.time())
                save(folder/'failure.json',result);marker.unlink(missing_ok=True);save(state,result);raise
            break
        if not found:time.sleep(3)
    hook.remove();save(state,dict(status='stopped',pid=os.getpid(),gpu=gpu,worker_id=worker_id,completed=completed,at=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--host',required=True,choices=['lyg0203','lyg0244','yangbo4','yangbo5']);p.add_argument('--models',type=Path)
    a=p.parse_args()
    if a.host=='yangbo5' and a.gpu==0:raise ValueError('GPU0 reserved for perception')
    if a.host=='yangbo5' and not (a.root/'operations/yangbo5_handoff.json').exists():raise ValueError('LTX handoff not recorded')
    run(a.root.resolve(),a.gpu,a.host,a.models)
