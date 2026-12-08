"""Durable bounded VLM calls with an enforced compact JSON grammar.

Old successful semantic receipts remain valid. New wire requests and retries live
in a separate namespace; historical incomplete responses are never overwritten or
completed by the program. This module never retries video generation.
"""
import base64
from functools import lru_cache
import io
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from PIL import Image
from world_harness.core import read, write, sha, fingerprint
from append_only_v2.primary_review import validate

POLICY = 'native_schema_vlm_transport_v4_isolated_media'
MAX_ATTEMPTS = 3


class VisualToolFailure(RuntimeError):
    def __init__(self, folder, reason):
        self.folder = str(Path(folder).resolve())
        super().__init__(f'VLM bounded recovery exhausted: {reason}; evidence: {self.folder}')


@lru_cache(maxsize=256)
def compact_grammar(schema_json):
    import xgrammar
    return str(xgrammar.Grammar.from_json_schema(
        schema_json, any_whitespace=False, indent=None, separators=(',', ':')))


def validate_result(value, schema):
    validate(value, schema)
    # This is a wire/content sanity check, not a category whitelist or object quota.
    if set(schema.get('properties', {})) == {'queries', 'uncertainties'}:
        for query in value['queries']:
            if (not query.strip() or re.search(r'[\x00-\x1f{}\[\]`"#]', query)
                    or len(query) > 160):
                raise ValueError('A segmentation query contains markup/control text or is not a short noun')


def instructions_for(instructions, schema):
    text = instructions + '\nOUTPUT CONTRACT: Return one complete compact JSON object. '
    text += 'Include every required field, then close the object. No comments, code fences or prose outside JSON. '
    if set(schema.get('properties', {})) == {'queries', 'uncertainties'}:
        text += ('Exact shape: {"queries":["object noun"],"uncertainties":[]}. '
                 'The example noun is a placeholder; use only object nouns visible in the image. '
                 'After queries, emit uncertainties (empty if none). Never put comments or JSON fragments in queries. ')
    elif (set(schema.get('properties', {})) == {'selected', 'limitations'} and
          set(schema['properties']['selected']['items']['properties']) == {'candidate_id','label','reason'}):
        text += ('Exact shape: {"selected":[{"candidate_id":"ID from the supplied batch",'
                 '"label":"actual object noun","reason":"visual reason"}],"limitations":[]}. '
                 'Example text is only a format placeholder. Inspect every supplied mask and include '
                 'each useful recognizable instance, with its actual candidate ID. '
                 'Return an empty selected list only when every candidate is unusable, and explain '
                 'the visual reasons in limitations. Do not reject useful coarse masks for minor errors. ')
    return text + '\nJSON schema: ' + json.dumps(schema, ensure_ascii=False, separators=(',', ':'))


def structured_output(schema):
    # Send JSON Schema to the actual server; compiled client EBNF is version-specific.
    return dict(json=schema,disable_any_whitespace=True)


def isolated_content(content):
    from copy import deepcopy
    from uuid import uuid4
    result=deepcopy(content)
    for item in result:
        if item.get('type')=='image_url':item['uuid']=uuid4().hex
    return result


def call(folder, images, context, schema, instructions, config):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cfg = read(config) if not isinstance(config, dict) else config
    encoded = []; descriptors = []
    for label, path in images:
        with Image.open(path) as im:
            im = im.convert('RGB'); im.thumbnail((1344, 1344))
            buf = io.BytesIO(); im.save(buf, format='JPEG', quality=92)
        raw = buf.getvalue(); encoded.append(raw)
        descriptors.append(dict(label=label, source_sha256=sha(path),
            encoded_sha256=__import__('hashlib').sha256(raw).hexdigest()))
    identity = dict(tool='scene_visual_tools_v1', images=descriptors, context=context,
                    schema=schema, instructions=instructions, config_sha256=fingerprint(cfg))
    key = fingerprint(identity)
    if (folder/'request.json').exists() and read(folder/'request.json') != identity:
        raise ValueError('VLM tool inputs changed')
    if (folder/'response.json').exists():
        saved = read(folder/'response.json')
        if saved['request_sha256'] != key: raise ValueError('VLM tool inputs changed')
        validate_result(saved['result'], schema)
        return saved
    write(folder/'request.json', identity)
    content = [dict(type='text', text=json.dumps(context, ensure_ascii=False))]
    content.extend(dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,'+
        base64.b64encode(raw).decode())) for raw in encoded)
    structured = structured_output(schema)
    system = instructions_for(instructions, schema)
    transport = folder/POLICY; transport.mkdir(exist_ok=True)
    # Keep the original token budget: no object quota or inventory truncation.
    budget = 4096
    wire = dict(policy=POLICY, semantic_request_sha256=key, system=system,
        structured_output=structured, temperature=0, max_tokens=budget, max_attempts=MAX_ATTEMPTS)
    if (transport/'request.json').exists() and read(transport/'request.json') != wire:
        raise ValueError('VLM wire request changed during recovery')
    write(transport/'request.json', wire)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic(); errors = []
    for attempt in range(MAX_ATTEMPTS):
        stage = transport/f'{attempt:02d}'; stage.mkdir(exist_ok=True)
        correction = '' if not errors else ('\nThe prior response was unusable: '+errors[-1]+
            '. Reinspect the same images and return the complete required JSON. '
            'Do not repeat formatting/blank characters, embed comments in nouns, or omit required fields.')
        attempt_identity = dict(wire_sha256=sha(transport/'request.json'), correction=correction)
        if (stage/'request.json').exists() and read(stage/'request.json') != attempt_identity:
            raise ValueError('VLM retry inputs changed')
        write(stage/'request.json', attempt_identity)
        write(transport/'progress.json', dict(stage='requesting', attempt=attempt, at=time.time()))
        try:
            if (stage/'error.json').exists():
                errors.append(read(stage/'error.json')['reason']); continue
            if (stage/'raw.json').exists(): raw = read(stage/'raw.json')
            else:
                body = dict(model=cfg['model'], messages=[dict(role='system', content=system+correction),
                    dict(role='user', content=isolated_content(content))], temperature=0, max_tokens=budget, stream=False,
                    structured_outputs=structured)
                write(stage/('media_'+str(time.time_ns())+'.json'),dict(uuids=[part.get('uuid') for part in body['messages'][1]['content'] if part.get('type')=='image_url'],source_descriptors=descriptors))
                req = urllib.request.Request(cfg['endpoint'], data=json.dumps(body).encode(),
                    headers={'Content-Type':'application/json'})
                with opener.open(req, timeout=cfg.get('timeout_seconds', 120)) as response:
                    raw = json.load(response)
                write(stage/'raw.json', raw)
            choice = raw['choices'][0]; text = choice['message']['content']
            if choice.get('finish_reason') != 'stop':
                reason = 'repeated whitespace' if re.search(r'\s{128,}', text) else 'incomplete JSON response'
                raise ValueError(reason+' (finish_reason='+str(choice.get('finish_reason'))+')')
            value = json.loads(text); validate_result(value, schema)
        except (ValueError, TypeError, KeyError, IndexError, urllib.error.URLError, TimeoutError) as error:
            detail=error.read().decode('utf-8',errors='replace')[:2000] if isinstance(error,urllib.error.HTTPError) else ''
            reason = (str(error)+' '+detail).strip()[:2350]
            write(stage/'error.json', dict(reason=reason, error_type=type(error).__name__, at=time.time()))
            errors.append(reason); continue
        result = dict(result=value, request_sha256=key, backend='resident_local_vlm',
            requested_model=cfg['model_family'], model_alias=cfg['model'],
            elapsed_s=time.monotonic()-started, usage=raw.get('usage'), transport_policy=POLICY,
            wire_request=dict(path=str(transport/'request.json'), sha256=sha(transport/'request.json')),
            raw_response=dict(path=str(stage/'raw.json'), sha256=sha(stage/'raw.json')), attempts=attempt+1)
        write(folder/'response.json', result)
        write(transport/'progress.json', dict(stage='complete', attempt=attempt, at=time.time()))
        return result
    write(transport/'progress.json', dict(stage='failed', attempts=MAX_ATTEMPTS, errors=errors, at=time.time()))
    raise VisualToolFailure(transport, errors[-1])
