"""Hash-verified resumable collection of immutable completed H3 outputs."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def collect(remote, destination, ssh, retry=lambda f: f()):
    remote = str(remote)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    local = {p.name: dict(size=p.stat().st_size, sha256=sha(p))
             for p in destination.iterdir() if p.is_file()}
    code = '''import hashlib,json
from pathlib import Path
p=Path(REMOTE);local=LOCAL
assert json.loads((p/'receipt.json').read_text())['status']=='complete'
rows=[]
for f in sorted(p.iterdir()):
 if not f.is_file() or f.is_symlink():raise ValueError('Unexpected output entry')
 size=f.stat().st_size;n=local.get(f.name,{}).get('size',0)
 with f.open('rb') as s:full=hashlib.file_digest(s,'sha256').hexdigest()
 prefix=None
 if 0<n<size:
  h=hashlib.sha256()
  with f.open('rb') as s:
   left=n
   while left:
    data=s.read(min(left,1024*1024));assert data;h.update(data);left-=len(data)
  prefix=h.hexdigest()
 rows.append(dict(name=f.name,size=size,sha256=full,prefix_sha256=prefix))
print(json.dumps(rows))
'''.replace('REMOTE', repr(remote)).replace('LOCAL', repr(local))
    result = retry(lambda: ssh(shlex.join(['python3', '-c', code]),
        capture_output=True, text=True, timeout=120))
    manifest = json.loads(result.stdout)
    rows = []
    for entry in manifest:
        name = entry['name']
        assert Path(name).name == name and name not in ('.', '..')
        target = destination/name
        prior = local.get(name)
        offset = 0
        if prior and prior['size'] == entry['size'] and prior['sha256'] == entry['sha256']:
            rows.append(dict(name=name, reused=True, bytes_received=0)); continue
        if prior and 0 < prior['size'] < entry['size'] and prior['sha256'] == entry['prefix_sha256']:
            offset = prior['size']
        # A mismatched partial payload is kept for diagnosis, never trusted.
        elif target.exists():
            archive = destination.parent/'collection_mismatches'
            archive.mkdir(exist_ok=True)
            target.rename(archive/(name+'.'+str(time.time_ns())))
        code = ('import shutil,sys;f=open('+repr(str(Path(remote)/name))+',"rb");'
                'f.seek('+str(offset)+');shutil.copyfileobj(f,sys.stdout.buffer,1024*1024)')
        # An interrupted transfer leaves a verifiable prefix for the next call.
        with target.open('ab' if offset else 'wb') as stream:
            ssh(shlex.join(['python3', '-c', code]), stdout=stream,
                stderr=subprocess.PIPE, timeout=3600)
        assert target.stat().st_size == entry['size'] and sha(target) == entry['sha256'], name
        rows.append(dict(name=name, resumed_from=offset, bytes_received=entry['size']-offset))
    receipt = dict(policy='hash_verified_resumable_collection_v1', at=time.time(),
                   remote=remote, files=manifest, transfers=rows)
    (destination.parent/'collection_receipt.json').write_text(json.dumps(receipt, indent=2))
    return receipt
