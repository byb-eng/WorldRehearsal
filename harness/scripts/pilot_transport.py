"""Native harness transport; exactly one durable request per model/segment."""
from pathlib import Path
import time
import numpy as np
from world_harness.core import read,write,sha,freeze_copy,fingerprint
from model_contracts import clock,profile
from model_input_adapter import validate_short
from native_control import prepare,verify

def run(root,number,service,model):
 f=Path(root)/f't{number:03d}';src=f/'input';dst=f/f'native_{model}_input';plan=read(f/'plan.json');service=Path(service);p=profile(model)
 assert (plan['frames'],plan['fps'])==(p['frames'],p['fps'])
 for name in ['initial.png','reference.mp4']:freeze_copy(src/name,dst/name)
 text=validate_short((src/'prompt.txt').read_text());prompt=dst/'prompt.txt'
 if prompt.exists():assert prompt.read_text()==text
 else:prompt.write_text(text)
 neg=dst/'negative_prompt.txt';negative=p.get('negative_prompt','')
 if neg.exists():assert neg.read_text()==negative
 else:neg.write_text(negative)
 vals=dict(c2w=np.asarray(plan['cameras']),intrinsic=np.asarray(plan['reference_intrinsic']),source_intrinsic=np.asarray(plan['reference_intrinsic']),pixel_affine=np.eye(3),times=clock(model).times())
 camera=dst/'camera.npz'
 if camera.exists():
  with np.load(camera) as z:
   for k,v in vals.items():assert np.array_equal(z[k],v)
 else:np.savez_compressed(camera,**vals)
 control='control.npz' if model=='wan13' else 'control.mp4'
 gate=verify(dst,model,'harness') if (dst/control).exists() else prepare(dst,model,'harness')
 files=dict(gate['files_sha256']);files['negative_prompt.txt']=sha(neg)
 jid=fingerprint(dict(root=str(Path(root).resolve()),segment=number,files=files,seed=42));job=service/'requests'/jid
 request=dict(seed=42,steps=p['steps'],cfg=p['cfg'],shift=p['shift'],frames=p['frames'],valid_frames=p['frames'],fps=p['fps'],size=[p['height'],p['width']],reference_image='initial',arm='harness',mode='blur' if model=='nano' else 'generic_rgb',protocol_sha256=sha(service/'protocol.json'),model_profile_sha256=sha(service/'model_profile.json'),files_sha256=files,inputs=str(dst),output=str(f/'output'))
 if (job/'request.json').exists():assert read(job/'request.json')==request
 else:write(job/'request.json',request)
 write(f/'output/job.json',dict(id=jid,queue=str(job),seed=42,model=model))
 if not any((job/n).exists() for n in ['claim','complete.json','failure.json']):write(service/'pending'/(jid+'.json'),dict(request_sha256=sha(job/'request.json')))
 deadline=time.monotonic()+14400
 while not (job/'complete.json').exists():
  if (job/'failure.json').exists():raise RuntimeError('Backend failure retained: '+str(job))
  if time.monotonic()>deadline:raise TimeoutError('Durable job pending; never resubmit '+str(job))
  time.sleep(3)
 result=read(job/'complete.json');assert result['seed']==42 and result['sha256']==sha(f/'output/generated.mp4')
 assert result['frames']==p['frames'] and result['fps']==p['fps'] and result['control_supplied']
 return result
