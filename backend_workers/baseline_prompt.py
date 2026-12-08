"""Deterministic benchmark baseline text; no scene agent or reference input.

WorldMark's key-to-text suffix is our disclosed adapter for text-conditioned
models, not claimed as official authored prose. WBench calls the installed
text builder with the same first-turn default as the official text wrappers.
"""
from pathlib import Path
import hashlib,importlib.util
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'vendor/WBench').is_dir())
WORLD_MARK_ACTIONS={'W':'Move the camera forward.','S':'Move the camera backward.',
'A':'Move the camera to the left.','D':'Move the camera to the right.',
'L':'Turn the camera to the left.','R':'Turn the camera to the right.'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def worldmark(view,domain,image_index,key):
    if view not in ('first_view','third_view') or domain not in ('real','style') or type(image_index) is not int or not 0<=image_index<25 or key not in WORLD_MARK_ACTIONS:raise ValueError('Invalid official split/image/action')
    relative=f'{view}/prompt_{domain}.txt';source=ROOT/'third_party/WorldMark/arena_inputs'/relative
    lines=source.read_text().splitlines()
    if len(lines)!=25:raise ValueError('Official caption layout changed')
    caption=lines[image_index];prefix={'first_view':'First-person view.','third_view':'Third-person view.'}[view]
    if not caption.startswith(prefix):raise ValueError('Caption perspective mismatch')
    text=caption+'\n\nCamera action for this clip: '+WORLD_MARK_ACTIONS[key]+'\n'
    return dict(text=text,benchmark='worldmark',policy='verbatim_caption_fixed_action_suffix_v1',caption_source=f'{relative}:{image_index+1}',caption_source_sha256=sha(source),caption_verbatim=True,action_suffix_origin='local deterministic text adapter; no numeric movement claim',agent_used=False)
def wbench(case,turn):
    if type(turn) is not int or not 1<=turn<=len(case['interactions']):raise ValueError('Invalid turn')
    perspective=case['settings']['perspective']
    for old in case['interactions'][:turn-1]:
        if old['type']=='perspective_switch':
            changes={'fp_to_tp':'third_person','tp_to_fp':'first_person'}
            if old['action'] not in changes:raise ValueError('Unknown perspective transition')
            perspective=changes[old['action']]
    interaction=case['interactions'][turn-1]
    source=ROOT/'vendor/WBench/src/models/text/prompt_builder.py'
    spec=importlib.util.spec_from_file_location('_official_baseline_prompt',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if interaction['type']=='navigation':
        mapping=module.FIRST_PERSON_ACTIONS if perspective=='first_person' else module.THIRD_PERSON_ACTIONS
        if interaction['action'] not in mapping:raise ValueError('Missing official navigation prose; do not silently use generic fallback')
    elif interaction['type'] not in ('subject_action','event_edit','perspective_switch'):raise ValueError('Unknown interaction')
    text=module.build_turn_prompt(case,interaction,perspective=perspective,is_first_turn=False)
    if not text.strip():raise ValueError('Empty official prompt')
    return dict(text=text+'\n',benchmark='wbench',policy='official_text_builder_no_scene_rewrite_v1',source_sha256=sha(source),perspective=perspective,agent_used=False,
        difference_from_current_official_wrappers='Track explicit perspective switches for subsequent turns; wrappers use initial perspective. No difference for constant-perspective navigation.')
