"""WorldMark LTX campaign: fixed task timing, separate causal histories."""
from pathlib import Path
import hashlib,json,os
ROOT=Path('/mnt/users/yangbo/inductiveWM')
SOURCE=ROOT/'artifacts/worldmark_harness_v1_lightx2v_20261103'
BATCH=Path(os.environ.get('WORLDMARK_LTX_BATCH',str(ROOT/'artifacts/worldmark_ltx25_harness_v1_20261103')))
CACHE=ROOT/'.cache/ltx25_a100'
FROZEN=ROOT/'harness_versions'/os.environ.get('WORLDMARK_LTX_HARNESS_VERSION','harness_v1_9')
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def freeze(p,v):
 p=Path(p)
 if p.exists():assert read(p)==v, 'Frozen request changed: '+str(p)
 else:save(p,v)
