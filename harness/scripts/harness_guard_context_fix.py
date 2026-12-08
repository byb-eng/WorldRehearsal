"""Carry actual author findings to the guard without changing approval policy."""
import hashlib
import json
from pathlib import Path

def enrich(folder, context):
    folder=Path(folder)
    if folder.name!='agent_prompt_guard':return context
    author=folder.parent/'agent_preflight'
    response=json.loads((author/'response.json').read_text())
    source_hash=hashlib.sha256((author/'request.json').read_bytes()).hexdigest()
    if (response.get('backend')!='logged_in_codex_cli' or response.get('status')!='ok'
            or response['request_sha256']!=source_hash
            or context['preflight_request_sha256']!=source_hash
            or response['result']['segment_prompt']!=context['final_prompt']):
        raise ValueError('Author evidence does not match the actual guarded prompt')
    return dict(context,author_findings=response['result']['findings'],
        author_reason=response['result']['reason'],
        author_response_sha256=hashlib.sha256((author/'response.json').read_bytes()).hexdigest())

def install():
    from scene_harness import conditioning
    if getattr(conditioning.agent,'_author_context_fixed',False):return
    original=conditioning.agent
    def corrected(folder,context,*args,**kwargs):
        return original(folder,enrich(folder,context),*args,**kwargs)
    corrected._author_context_fixed=True
    conditioning.agent=corrected
