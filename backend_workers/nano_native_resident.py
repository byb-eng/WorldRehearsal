"""Isolated native-frame Nano candidate. Requires a NEW batch/admission/runtime manifest."""
import argparse
from native_control import verify as verify_native_control
from native_delivery import deliver as deliver_native
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import traceback
from native_worker_io import ROOT, read, sha, save

def unwrap(result):
    import numpy as np
    import torch
    result=result[0] if isinstance(result,list) else result
    payload=getattr(result,'multimodal_output',None) or {}
    value=payload.get('video')
    if value is None:value=result.images
    if isinstance(value,list) and len(value)==1:value=value[0]
    if isinstance(value,dict):value=value['video'] if 'video' in value else value['frames']
    if isinstance(value,tuple):value=value[0]
    if isinstance(value,torch.Tensor):
        value=value.detach().float().cpu()
        if value.ndim==5:value=value[0]
        if value.shape[0] in (3,4):value=value.permute(1,2,3,0)
        value=value.numpy()
    value=np.asarray(value)
    if value.ndim==5:value=value[0]
    assert value.shape==(121,720,1280,3),value.shape
    assert np.isfinite(value).all()
    return value

def run(args):
    base=args.root.resolve();gpu=args.gpu;host=args.host;wid=f'{host}_gpu{gpu}'
    assert host in ['yangbo4','yangbo5','lyg0203','lyg0244']
    assert not (host=='yangbo5' and gpu==0)
    admission=read(base/'operations/admission'/f'{wid}.json')
    assert admission['admitted'] and admission['host']==host and admission['gpu']==gpu
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
        HF_HUB_CACHE=str(ROOT/'.cache/cosmos3/hf_hub'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    lock=open(f'/tmp/nano_benchmark_gpu{gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard=Path(f'/tmp/lightx2v_a100_20261103/locks/gpu{gpu}.lock');guard.parent.mkdir(parents=True,exist_ok=True)
    shared=guard.open('a');fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    assert free>=65000,free
    runtime=read(base/'runtime_manifest.json')
    for name,digest in runtime['files_sha256'].items():assert sha(ROOT/name)==digest,name
    assert sha(Path(__file__))==runtime['worker_sha256']
    state=base/'workers'/f'{wid}.json'
    def update(status,**kw):save(state,dict(status=status,pid=os.getpid(),worker_id=wid,host=host,hostname=socket.gethostname(),gpu=gpu,at=time.time(),**kw))
    update('loading')
    import numpy as np
    import torch
    from PIL import Image
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from diffusers.utils import export_to_video
    started=time.monotonic()
    omni=Omni(model='/mnt/public/models/nvidia/Cosmos3-Nano',model_class_name='Cosmos3OmniDiffusersPipeline',
        enforce_eager=True,vae_use_tiling=True,cfg_parallel_size=1,ulysses_degree=1)
    load_seconds=time.monotonic()-started;completed=0
    try:
        while not (base/'STOP_WORKERS').exists():
            update('idle',completed=completed,load_seconds=load_seconds);found=False
            markers=list((base/'pending').glob('*.json'))
            markers.sort(key=lambda p:(0 if f'_{args.prefer_arm}_' in p.name else 1,p.stat().st_mtime,p.name))
            for marker in markers:
                folder=base/'requests'/marker.stem
                if not (folder/'request.json').exists():continue
                if any((folder/n).exists() for n in ['complete.json','failure.json']):marker.unlink(missing_ok=True);continue
                try:(folder/'claim').mkdir()
                except FileExistsError:continue
                found=True;save(folder/'claim/owner.json',dict(pid=os.getpid(),worker_id=wid,gpu=gpu,at=time.time()))
                try:
                    req=read(folder/'request.json');src=Path(req['inputs']);out=Path(req['output']);out.mkdir(parents=True,exist_ok=True)
                    assert [req[k] for k in ['seed','steps','cfg','shift','frames','valid_frames','fps']]==[42,35,3,10,121,121,24]
                    assert req['size']==[720,1280] and req['mode']==('blur' if req['arm']=='harness' else 'none')
                    assert req['protocol_sha256']==sha(base/'protocol.json') and req['model_profile_sha256']==sha(base/'model_profile.json')
                    for name,digest in req['files_sha256'].items():assert sha(src/name)==digest,name
                    save(folder/'native_input_validation.json',verify_native_control(src,'nano',req['arm']))
                    image=Image.open(src/'initial.png').convert('RGB');assert image.size==(1280,720)
                    prompt=dict(prompt=(src/'prompt.txt').read_text(),negative_prompt='',modalities=['video'])
                    extra=dict(flow_shift=10.,max_sequence_length=4096)
                    if req['arm']=='baseline':prompt['multi_modal_data']={'image':image}
                    else:
                        import av
                        with av.open(str(src/'control.mp4')) as cap:assert sum(1 for _ in cap.decode(video=0))==121
                        prompt['multi_modal_data']={'video':[np.asarray(image)]}
                        extra.update(blur=dict(control_path=str(src/'control.mp4')),num_first_chunk_conditional_frames=1,
                            num_video_frames_per_chunk=121,max_frames=121,control_guidance=1.5,resolution='720',emphasize_control_in_prompt=True)
                    effective_text=prompt['prompt']
                    if req['arm']=='harness':
                        from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE
                        suffix=COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE.format(hint_names='blur')
                        effective_text=f"{effective_text.rstrip()} {suffix.lstrip()}".strip()
                    save(folder/'effective_user_text.json',dict(text=effective_text,scope='User text after Transfer suffix; excludes system template and multimodal tokenization',suffix_enabled=req['arm']=='harness'))
                    sp=OmniDiffusionSamplingParams(height=720,width=1280,num_frames=121,fps=24,frame_rate=24,
                        num_inference_steps=35,guidance_scale=3.,generator=torch.Generator(device='cpu').manual_seed(42),extra_args=extra)
                    save(folder/'effective_request.json',dict(extra=extra,seed=42,steps=35,guidance_scale=3,
                        prompt_sha256=sha(src/'prompt.txt'),first_frame='image I2V' if req['arm']=='baseline' else 'one first-chunk conditional video frame',
                        control_supplied=req['arm']=='harness',backend_control_prompt_suffix_default=req['arm']=='harness'))
                    update('generating',job=folder.name,completed=completed)
                    save(folder/'started.json',dict(pid=os.getpid(),worker_id=wid,gpu=gpu,request_sha256=sha(folder/'request.json'),at=time.time()))
                    start=time.monotonic();value=unwrap(omni.generate(prompt,sp));generation_seconds=time.monotonic()-start
                    scratch=Path(tempfile.mkdtemp(prefix='nano_benchmark_'))
                    export_to_video(value,str(scratch/'native_generated.mp4'),fps=24,macro_block_size=1)
                    delivery=deliver_native(scratch/'native_generated.mp4',scratch,'nano')
                    for p in scratch.iterdir():
                        tmp=out/(p.name+'.upload');shutil.copyfile(p,tmp);assert sha(tmp)==sha(p);tmp.replace(out/p.name)
                    result=dict(status='complete',seed=42,frames=121,native_frames=121,fps=24,size=[720,1280],native_size=[720,1280],
                        checkpoint='Cosmos3-Nano_original',steps=35,cfg=3,shift=10,seconds=time.monotonic()-start,generation_seconds=generation_seconds,
                        mode=req['mode'],arm=req['arm'],reference_image='initial',control_supplied=req['arm']=='harness',
                        sha256=sha(out/'generated.mp4'),video_sha256=sha(out/'generated.mp4'),native_video_sha256=sha(out/'native_generated.mp4'),
                        request_sha256=sha(folder/'request.json'),worker_sha256=sha(Path(__file__)),pid=os.getpid(),gpu=gpu,worker_id=wid,at=time.time())
                    result.update(delivery)
                    save(out/'complete.json',result);save(folder/'complete.json',result);marker.unlink(missing_ok=True)
                    shutil.rmtree(scratch);del value;completed+=1;print('COMPLETE',folder.name,generation_seconds,flush=True)
                except Exception:
                    error=traceback.format_exc();save(folder/'failure.json',dict(status='failed',worker_id=wid,error=error,at=time.time()));marker.unlink(missing_ok=True)
                    update('failed',job=folder.name,error=error);raise
                break
            if not found:time.sleep(3)
    finally:
        omni.close()
    update('stopped',completed=completed)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--host',required=True);p.add_argument('--prefer-arm',choices=['baseline','harness'],default='harness')
    run(p.parse_args())
