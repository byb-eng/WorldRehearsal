"""Lossless punctuation recovery for explicit disabled-audio fields only."""
from copy import deepcopy
import re
from .core import write,fingerprint

def normalize(value,folder=None):
 result=deepcopy(value);prompt=result.get('segment_prompt')
 if not isinstance(prompt,str):return result
 changes=[]
 # Match whole lines only. Never discard a real sound instruction or extra prose.
 pattern=r'(?m)^(overall_soundscape|non_diegetic_music):[ \t]*\n[ \t]*(N/A[.。!！]?)[ \t]*(?=\n|$)'
 def replace(m):
  if m[2]=='N/A':return m[0]
  changes.append(dict(field=m[1],before=m[2],after='N/A'))
  return m[1]+':\nN/A'
 result['segment_prompt']=re.sub(pattern,replace,prompt)
 if changes and folder is not None:
  write(folder/'format_normalization.json',dict(policy='disabled_audio_punctuation_v1',changes=changes,
   raw_result_sha256=fingerprint(value),normalized_result_sha256=fingerprint(result),semantic_content_changed=False))
 return result
