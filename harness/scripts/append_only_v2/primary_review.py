"""Durable visual tasks for the current controlling agent, without child agents.

The controller prepares exact images/instructions/schema and yields. The same
agent inspects them and commits a hash-bound decision; resuming reuses it.
"""
from pathlib import Path

from PIL import Image

from world_harness.append_only_review import SCHEMA, INSTRUCTIONS
from world_harness.core import read, write, sha, fingerprint
from world_harness.integrated import strict


class PendingReview(RuntimeError):
    def __init__(self, folder):
        self.folder = str(Path(folder).resolve())
        super().__init__('Primary agent visual task pending: ' + self.folder)


def validate(value, schema):
    strict(value, schema)
    def bounds(item, spec):
        if spec['type'] == 'array':
            if not spec.get('minItems', 0) <= len(item) <= spec.get('maxItems', float('inf')):
                raise ValueError('Review array violates its required size')
            for element in item: bounds(element, spec['items'])
        elif spec['type'] == 'object':
            for key, element in item.items(): bounds(element, spec['properties'][key])
    bounds(value, schema)


def verify_pack(folder):
    folder = Path(folder)
    request = read(folder / 'request.json')
    if request['backend'] != 'current_primary_agent_v1':
        raise ValueError('Wrong visual task backend')
    if fingerprint(read(folder / 'schema.json')) != request['schema_sha256']:
        raise ValueError('Visual task schema changed')
    if fingerprint((folder / 'instructions.txt').read_text()) != request['instructions_sha256']:
        raise ValueError('Visual task instructions changed')
    for item in request['images']:
        if sha(folder / item['file']) != item['sha256']:
            raise ValueError('Visual task image changed')
    return request


def commit(folder, value, expected_request_sha256):
    folder = Path(folder).resolve()
    verify_pack(folder)
    if sha(folder / 'request.json') != expected_request_sha256:
        raise ValueError('Decision addresses a stale visual task')
    validate(value, read(folder / 'schema.json'))
    response = dict(result=value, request_sha256=expected_request_sha256,
        backend='current_primary_agent_v1', reviewer='current_controlling_agent',
        independent_reviewer=False, child_agents_started=0)
    path = folder / 'response.json'
    if path.exists() and read(path) != response:
        raise ValueError('Committed visual decision is immutable; use a revised draft')
    write(path, response)
    return response


def commit_automated(folder,value,expected_request_sha256,receipt):
    """Same frozen review packet, with truthful autonomous decision provenance."""
    folder=Path(folder).resolve();verify_pack(folder)
    if sha(folder/'request.json')!=expected_request_sha256:raise ValueError('Stale automated decision')
    validate(value,read(folder/'schema.json'))
    if sha(receipt['path'])!=receipt['sha256']:raise ValueError('Automated decision receipt changed')
    result=read(receipt['path'])
    if result['result']!=value or result['backend'] not in ('logged_in_codex_cli','resident_local_vlm'):raise ValueError('Unsupported automated decision')
    if result['backend']=='resident_local_vlm' and 'operation_sha256' not in read(folder/'request.json')['context']:
        raise ValueError('Local VLM may check masks, not approve world updates or plans')
    response=dict(result=value,request_sha256=expected_request_sha256,backend='current_primary_agent_v1',
        reviewer='harness_local_vlm' if result['backend']=='resident_local_vlm' else 'harness_visual_agent',decision_backend=result['backend'],independent_reviewer=False,
        automated_decision=receipt,requested_model=result['requested_model'])
    if (folder/'response.json').exists() and read(folder/'response.json')!=response:raise ValueError('Decision immutable')
    write(folder/'response.json',response);return response


def review(folder, context, images, *, schema=None, instructions=None):
    folder = Path(folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
    schema = SCHEMA if schema is None else schema
    instructions = INSTRUCTIONS if instructions is None else instructions
    attachments = []
    for i, source in enumerate(images):
        name = f'{i:02d}.jpg'; temporary = folder / (name + '.tmp')
        with Image.open(source) as im: im.convert('RGB').save(temporary, format='JPEG', quality=94)
        if (folder / name).exists() and sha(folder / name) != sha(temporary):
            raise ValueError('Frozen visual task image changed')
        temporary.replace(folder / name)
        attachments.append(dict(file=name, sha256=sha(folder / name), source_sha256=sha(source)))
    request = dict(context=context, images=attachments, backend='current_primary_agent_v1',
        schema_sha256=fingerprint(schema), instructions_sha256=fingerprint(instructions))
    if (folder / 'request.json').exists():
        if read(folder / 'request.json') != request:
            raise ValueError('Frozen visual task changed; use a new draft folder')
        verify_pack(folder)
    else:
        write(folder / 'schema.json', schema)
        (folder / 'instructions.txt').write_text(instructions)
        write(folder / 'request.json', request)
    verify_pack(folder)
    if not (folder / 'response.json').exists(): raise PendingReview(folder)
    response = read(folder / 'response.json')
    if response['request_sha256'] != sha(folder / 'request.json') or response['backend'] != request['backend']:
        raise ValueError('Stale visual decision')
    validate(response['result'], schema)
    return response
