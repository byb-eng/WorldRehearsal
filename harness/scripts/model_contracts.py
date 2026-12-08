"""Observed native profiles; preserve native output, not old canonical124 mapping.

These are candidate execution contracts grounded in completed runs. They are not
claims that each checkpoint has a corresponding official benchmark baseline.
"""
from inference_contract import FrameClock
PROFILES={
 'h3':dict(checkpoint='MiniMax-H3 original',engine='LightX2V streamfixed',width=1344,height=768,frames=124,fps=24,steps=50,reference_mode='reference_video',baseline_definition='same H3 checkpoint, image/text, no guide video'),
 'ltx':dict(checkpoint='LTX-2.5-22B distilled + Layout-to-Render LoRA 1.0',engine='LTX ICLoraPipeline',width=1344,height=768,frames=129,fps=24,reference_mode='layout_to_render',baseline_definition='same checkpoint and Layout LoRA, reference video absent; not bare base model'),
 'wan22':dict(checkpoint='Wan2.2-Fun-5B-Control original BF16',engine='VideoX-Fun',width=1280,height=704,frames=129,fps=24,steps=40,cfg=6,shift=5,reference_mode='generic_rgb',negative_prompt='',baseline_definition='same control checkpoint, current image; control video absent'),
 'wan13':dict(checkpoint='Wan2.1-Fun-V1.1-1.3B-Control original BF16',engine='VideoX-Fun',width=832,height=480,frames=81,fps=16,steps=50,cfg=6,shift=3,reference_mode='generic_rgb',negative_prompt='Overlaid text, watermarks, malformed objects, heavy compression artifacts.',baseline_definition='same control checkpoint, current image; control video absent'),
 'nano':dict(checkpoint='Cosmos3-Nano original BF16',engine='vLLM-Omni',width=1280,height=720,frames=121,fps=24,steps=35,cfg=3,shift=10,reference_mode='blur_precomputed_control',negative_prompt='',baseline_definition='same checkpoint, image I2V; no control video'),
}
def profile(model):
 if model not in PROFILES:raise ValueError('Unknown model')
 return dict(PROFILES[model],model=model,seed=42,output_policy='native_frames_native_fps_no_retime_no_trim',generation_ready=False)
def clock(model):
 p=profile(model);return FrameClock(p['frames'],p['fps'])
def worldmark_windows(model):
 c=clock(model);n=round(20/float(c.duration));seconds=n*float(c.duration)
 if abs(seconds/20-1)>.1:raise ValueError('WorldMark duration tolerance exceeded')
 return dict(windows_per_key=n,seconds_per_key=seconds,deviation_percent=100*(seconds/20-1))
