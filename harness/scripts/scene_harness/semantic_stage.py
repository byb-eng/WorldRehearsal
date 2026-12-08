"""One durable semantic call, with at most one explicit contract correction.

No nested retries. Transport/timeout failures are distinct from invalid decisions;
cached invalid decisions are never silently approved or resampled on resume.
"""
from pathlib import Path
import time
from PIL import Image
from world_harness.core import read,write,sha,fingerprint


class ContractFailure(ValueError):
    pass


def agent(stage,payload,images,schema,instructions,validator):
    from harness_ablation_agent import infer,completed_visual_result
    stage=Path(stage);stage.mkdir(parents=True,exist_ok=True)
    inputs=dict(payload=payload,images=[dict(label=label,path=str(Path(path).resolve()),sha256=sha(path)) for label,path in images],
        schema=schema,instructions=instructions,contract='bounded_semantic_stage_v1')
    if (stage/'request.json').exists() and read(stage/'request.json')!=inputs:raise ValueError('Semantic stage inputs changed')
    write(stage/'request.json',inputs)
    if (stage/'response.json').exists():
        result=read(stage/'response.json')
        if result['request_sha256']!=sha(stage/'request.json'):raise ValueError('Semantic response binding changed')
        validator(result['result'],payload);return result
    feedback=None
    for attempt in range(2):
        folder=stage/f'attempt_{attempt:03d}';folder.mkdir(exist_ok=True)
        packet=dict(payload,images=[],contract_feedback=feedback)
        for i,(label,path) in enumerate(images):
            target=folder/f'{i:03d}_{label}.jpg'
            if not target.exists():
                with Image.open(path) as image:image.convert('RGB').save(target,quality=94)
            packet['images'].append(dict(file=target.name,sha256=sha(target)))
        if (folder/'started.json').exists():result=completed_visual_result(folder)
        else:
            write(folder/'started.json',dict(at=time.time(),request_sha256=sha(stage/'request.json')))
            result=infer(folder,packet,900,schema=schema,instructions=instructions+
                '\nReturn English JSON. Use only the supplied IDs and the exact schema. '
                'If contract_feedback is present, repair its explicit errors using the same evidence.',
                validator=lambda value,request:value)
        try:validator(result['result'],payload)
        except ValueError as error:
            feedback=dict(error=str(error),invalid_result=result['result'])
            write(folder/'contract_failure.json',feedback)
            continue
        result=dict(result,request_sha256=sha(stage/'request.json'),attempt=attempt)
        write(stage/'response.json',result);return result
    write(stage/'failed.json',dict(error=feedback['error'],actual_calls=2,reason='Contract correction budget exhausted'))
    raise ContractFailure(feedback['error'])
