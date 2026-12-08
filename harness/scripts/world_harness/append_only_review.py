"""Hash-bound visual review for a concrete append-only world draft."""
from pathlib import Path
import time

from PIL import Image

from .core import read,write,sha,fingerprint
from .integrated import obj,STRING,STRINGS,BOOL,strict

SCHEMA=obj(dict(decision=dict(type='string',enum=['accept','reject']),reason=STRING,
    old_space_unchanged=BOOL,new_space_supported=BOOL,limitations=STRINGS))
INSTRUCTIONS='''Review a proposed append-only reference-world expansion from generated video.
The supplied images show actual observations, old reference, candidate reference,
and the selected supported surface. The original world must remain unchanged.
Judge whether the selected new surface is a reasonable COARSE GEOMETRIC HYPOTHESIS
for the visible static building, with suitable relative placement and shape.
Generated observations are not external truth. Partial surfaces and unsupported
holes may remain unknown; do not require invented fills, backfaces, or photorealism.
Grid and gray structure shading are intentional. Reject gross placement/identity
conflicts, unsupported additions, or changes to old assets. Consider the supplied
measured-camera diagnostics and their stated limitations, without claiming they
prove metric truth or general performance. Inspect images yourself; VLM reports
are fallible observations. Return the schema JSON only, no tools, no file changes.'''


def review(folder,context,images,*,schema=None,instructions=None):
    from harness_ablation_agent import infer,completed_visual_result
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    attachments=[]
    for index,path in enumerate(images):
        name=f'{index:02d}.jpg';temporary=folder/(name+'.tmp')
        with Image.open(path) as im:im.convert('RGB').save(temporary,format='JPEG',quality=94)
        if (folder/name).exists() and sha(folder/name)!=sha(temporary):
            raise ValueError('Frozen review image changed')
        temporary.replace(folder/name)
        attachments.append(dict(file=name,sha256=sha(folder/name),source_sha256=sha(path)))
    custom=schema is not None or instructions is not None
    schema=SCHEMA if schema is None else schema
    instructions=INSTRUCTIONS if instructions is None else instructions
    request=dict(context,images=attachments)
    if custom:request.update(schema_sha256=fingerprint(schema),instructions_sha256=fingerprint(instructions))
    if (folder/'request.json').exists() and read(folder/'request.json')!=request:
        raise ValueError('Frozen review request changed')
    write(folder/'request.json',request)
    if (folder/'response.json').exists():
        result=read(folder/'response.json')
        if result['request_sha256']!=sha(folder/'request.json'):raise ValueError('Stale review response')
        return result
    if (folder/'started.json').exists():result=completed_visual_result(folder)
    else:
        write(folder/'started.json',dict(at=time.time(),request_sha256=sha(folder/'request.json')))
        result=infer(folder,request,300,schema=schema,instructions=instructions,
                     validator=lambda v,q:strict(v,schema) or v)
    strict(result['result'],schema)
    result['request_sha256']=sha(folder/'request.json');write(folder/'response.json',result)
    return result
