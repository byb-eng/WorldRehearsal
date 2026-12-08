"""Native pre-submit file gate. Video geometry/timing are verified by decoding.

The gate cannot certify scene depth or generated camera following. It prevents
submission of stale 124-frame control files to other native clocks, and binds
reference cameras/K to the RGB pixel transform actually declared by the adapter.
"""
from pathlib import Path
import hashlib,json
from fractions import Fraction
import numpy as np
from PIL import Image
from inference_contract import validate_poses,transform_intrinsics
from model_contracts import profile,clock

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def video_info(path):
 import av
 with av.open(str(path)) as container:
  stream=container.streams.video[0];rate=stream.average_rate
  if rate is None:raise ValueError('Missing video FPS')
  frames=0;dimensions=set();timestamps=[]
  for frame in container.decode(video=0):
   frames+=1;dimensions.add((frame.width,frame.height))
   if frame.pts is None:raise ValueError('Missing video timestamp')
   timestamps.append(float(frame.pts*frame.time_base))
 if len(dimensions)!=1 or frames<2:raise ValueError('Empty or variable-size video')
 dt=np.diff(timestamps)
 if not np.allclose(dt,float(1/rate),atol=1e-6,rtol=1e-5):raise ValueError('Video PTS is not the declared constant FPS')
 return dict(frames=frames,fps_num=rate.numerator,fps_den=rate.denominator,size=list(next(iter(dimensions))),first_to_last_seconds=timestamps[-1]-timestamps[0])

def validate(folder,model,arm):
 folder=Path(folder);p=profile(model);c=clock(model)
 if arm not in ('baseline','harness'):raise ValueError('Unknown arm')
 with Image.open(folder/'initial.png') as image:
  if image.size!=(p['width'],p['height']):raise ValueError('Initial image not at native canvas')
 text=(folder/'prompt.txt').read_text()
 if not text.strip():raise ValueError('Empty actual model prompt')
 files=['initial.png','prompt.txt'];result=dict(model=model,arm=arm,profile=p,clock=c.receipt())
 if arm=='baseline':
  if any((folder/n).exists() for n in ('reference.mp4','control.mp4','control.npz','camera.npz')):raise ValueError('Baseline bundle must not contain reference controls')
 else:
  observed=video_info(folder/'reference.mp4')
  if (observed['frames'],Fraction(observed['fps_num'],observed['fps_den']),observed['size'])!=(c.frames,c.fps,[p['width'],p['height']]):raise ValueError('Actual reference differs from native model clock/canvas')
  with np.load(folder/'camera.npz',allow_pickle=False) as z:
   poses=z['c2w'];k=z['intrinsic'];source_k=z['source_intrinsic'];a=z['pixel_affine'];times=z['times']
  validate_poses(poses)
  if len(poses)!=c.frames or times.shape!=(c.frames,) or not np.allclose(times-times[0],c.times(),atol=1e-9):raise ValueError('Camera timestamps differ from reference frames')
  if not np.allclose(k,transform_intrinsics(source_k,a),atol=1e-9):raise ValueError('Intrinsics did not follow image/reference pixel transform')
  files+=['reference.mp4','camera.npz'];result.update(reference=observed)
 result['files_sha256']={n:sha(folder/n) for n in files}
 result['gate_scope']='Decoded input clock, canvas, pose rigidity and declared K transform; not scene-scale/trajectory semantics/quality or backend approval'
 return result
