"""Isolated native-clock Wan1.3B worker; explicit fresh batch and host admission required."""
import argparse,fcntl,os,socket,subprocess,time,traceback
from pathlib import Path
from native_worker_io import ROOT, read, sha, save
from native_control import verify as verify_native_control
from native_delivery import deliver as deliver_native

def run(gpu,batch,host):
    BATCH=Path(batch).resolve()
    admission=read(BATCH/'operations/admission'/f'{host}_gpu{gpu}.json')
    assert admission['admitted'] and admission['host']==host and admission['gpu']==gpu
    assert admission['hostname']==socket.gethostname(), 'Admission is for a different machine'
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    lock=open(f'/tmp/worldmark_wan_gpu{gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name,digest in read(BATCH/'source_manifest.json').items():assert sha(BATCH/'source'/name)==digest,name
    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    assert free>30000
    import av,cv2,numpy as np,torch
    from PIL import Image
    import reference_sensitivity_pilot as native
    from videox_fun.utils import get_image_latent,save_videos_grid
    state=BATCH/'workers'/f'{host}_gpu{gpu}.json';identity=dict(pid=os.getpid(),gpu=gpu,host=socket.gethostname())
    save(state,dict(identity,status='loading',at=time.time()))
    pipe=native.load_pipeline('wan');scheduler=dict(pipe.scheduler.config)
    completed=0
    while not (BATCH/'STOP_WORKERS').exists():
        save(state,dict(identity,status='idle',completed=completed,at=time.time()));found=False
        for marker in sorted((BATCH/'pending').glob('*.json'),key=lambda p:p.stat().st_mtime):
            job=BATCH/'requests'/marker.stem
            if any((job/n).exists() for n in ['complete.json','failure.json']):marker.unlink(missing_ok=True);continue
            try:(job/'claim').mkdir()
            except FileExistsError:continue
            found=True;save(job/'claim/owner.json',dict(identity,at=time.time()))
            try:
                req=read(job/'request.json');src=Path(req['inputs']);out=Path(req['output']);out.mkdir(parents=True,exist_ok=True)
                assert sha(job/'request.json')==read(marker)['request_sha256']
                assert req['protocol_sha256']==sha(BATCH/'protocol.json') and req['model_profile_sha256']==sha(BATCH/'model_profile.json')
                for k,v in dict(seed=42,steps=50,cfg=6,shift=3,frames=81,valid_frames=81,fps=16,size=[480,832]).items():assert req[k]==v,k
                for n,digest in req['files_sha256'].items():assert sha(src/n)==digest,n
                assert (req['mode']=='generic_rgb')==(req['arm']=='harness')
                save(job/'native_input_validation.json',verify_native_control(src,'wan13',req['arm']))
                photo=Image.open(src/'initial.png').convert('RGB').resize((832,480),Image.Resampling.LANCZOS)
                initial=get_image_latent(str(src/'initial.png'),sample_size=[480,832]);control=None
                if req['arm']=='harness':
                    array=np.load(src/'control.npz')['frames'];assert array.shape==(81,480,832,3)
                    control=torch.from_numpy(array.copy()).permute(3,0,1,2)[None].float()/255
                pipe.scheduler=type(pipe.scheduler).from_config(scheduler)
                save(state,dict(identity,status='generating',job=job.name,at=time.time()))
                assert not (out/'started.json').exists(),'Unknown prior generation must be inspected'
                started=dict(identity,at=time.time(),request_sha256=sha(job/'request.json'));save(out/'started.json',started);save(job/'started.json',started)
                start=time.time()
                with torch.inference_mode():
                    video=pipe(prompt=(src/'prompt.txt').read_text(),negative_prompt=(src/'negative_prompt.txt').read_text(),
                        num_frames=81,height=480,width=832,num_inference_steps=50,guidance_scale=6,shift=3,
                        generator=torch.Generator(device='cuda').manual_seed(42),control_video=control,
                        start_image=initial,ref_image=initial,clip_image=photo).videos
                assert torch.isfinite(video).all() and video.shape[2]==81
                save_videos_grid(video,str(out/'native_generated.mp4'),fps=16);del video
                delivery=deliver_native(out/'native_generated.mp4',out,'wan13')
                result=dict(status='complete',seed=42,steps=50,cfg=6,shift=3,frames=81,native_frames=81,fps=16,native_fps=16,
                    size=[480,832],native_size=[480,832],mode=req['mode'],arm=req['arm'],reference_image='initial',
                    control_supplied=control is not None,checkpoint='Wan2.1-Fun-V1.1-1.3B-Control_original_BF16',
                    sha256=sha(out/'generated.mp4'),native_sha256=sha(out/'native_generated.mp4'),last_sha256=sha(out/'last.png'),
                    request_sha256=sha(job/'request.json'),
                    worker_sha256=sha(__file__),seconds=time.time()-start,**identity)
                result.update(delivery)
                save(out/'complete.json',result);save(job/'complete.json',result);marker.unlink(missing_ok=True)
                del control,initial;completed+=1;print('COMPLETE',job.name,flush=True)
            except BaseException:
                save(job/'failure.json',dict(identity,error=traceback.format_exc(),at=time.time()));traceback.print_exc()
            break
        if not found:time.sleep(3)
    save(state,dict(identity,status='stopped',at=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--host',choices=['yangbo4','yangbo5','lyg0203','lyg0244'],required=True)
    a=p.parse_args();run(a.gpu,a.root,a.host)
