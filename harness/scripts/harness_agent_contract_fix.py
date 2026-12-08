"""Precise contract feedback before semantic review; never change model answers."""
from collections import Counter
from pathlib import Path
import json
import re

POLICY='explicit_agent_contract_feedback_v1'
MOTION_POLICY='explicit_current_motion_aggregation_v1'
MOTION_REVIEW='''
Report camera_motion for THIS segment by aggregating camera_following exactly:
any conflict -> conflict; otherwise any uncertain -> uncertain; otherwise consistent.
Keep earlier pose-chain drift in findings and memory_eligible; do not use earlier
drift alone to override this segment's four-dimensional aggregate. If current
visual evidence establishes a conflict, identify that evidence in the relevant
dimension. Do not invent a conflict or upgrade an uncertain dimension to force
agreement with an overall verdict. Keep memory_eligible=false when warranted.
'''
AUTHOR='''
Execution contract clarification:
retention_analysis contains ONLY one labeled retention line per defined reference.
Do not put an extra paragraph, explanation, or unlabelled sentence in that section.
Scene instructions belong in detailed_description; uncertainty and audit reasoning
belong in findings/reason. Keep supported content when relocating a paragraph.
The 350-500 word range is guidance. When the evidence supports a shorter or longer
description, explicitly acknowledge the departure and its evidence-based reason in
findings using "Length departure:". Do not invent content to reach a word count or
claim a description meets the range without checking. A count correction can be
resolved by preserving the scene prompt and accurately correcting findings/reason.
'''


def detailed_error(value,request,error):
    from world_harness.h3_prompt_contract import split_sections
    message=str(error)
    if 'Camera motion verdict must include progression' in message:
        checks=value.get('camera_following',{})
        verdicts={k:v.get('verdict') for k,v in checks.items()}
        expected='conflict' if 'conflict' in verdicts.values() else 'uncertain' if 'uncertain' in verdicts.values() else 'consistent'
        return message+'. Current dimension verdicts: '+repr(verdicts)+'. These aggregate to '+repr(expected)+', but camera_motion is '+repr(value.get('camera_motion'))+'. '+MOTION_REVIEW
    if 'Retention requires one labeled line' in message:
        lines=split_sections(value['segment_prompt']).get('retention_analysis','').splitlines()
        pattern=r'^\s*<(?:Picture|Video|Subject)\s+\d+>(?:\s*\([^\n]*\))?\s*:\s*(?:fully_preserved|partially_preserved|attribute_transfer|weak_reference)\s*[-–—]\s*\S'
        bad=[dict(line=i+1,text=line) for i,line in enumerate(lines) if line.strip() and not re.match(pattern,line)]
        return message+'. Invalid lines: '+repr(bad)+'. Move unlabelled prose to detailed_description or findings as appropriate; retention_analysis must contain only labeled entries. Do not merely rewrite the extra paragraph in the same section.'
    if 'Output review must cover all canonical objects' in message:
        expected={x['id'] for x in request['objects']};counts=Counter(x['object_id'] for x in value['objects'])
        return message+'. Missing IDs: '+repr(sorted(expected-set(counts)))+'; duplicate IDs: '+repr(sorted(k for k,v in counts.items() if v>1))+'; unexpected IDs: '+repr(sorted(set(counts)-expected))+'. Review each supplied ID exactly once. Uncertain or offscreen is permitted when supported; do not invent visibility or raise confidence.'
    return message


def checked_validator(original,stage):
    def validate(value,request):
        try:result=original(value,request)
        except ValueError as error:raise ValueError(detailed_error(value,request,error)) from error
        if stage=='agent_preflight' and request.get('prompt_authorship_mode')!='single_writer_v1' and value.get('ready_for_generation') and value.get('alignment')!='conflict':
            from world_harness.h3_prompt_contract import format_audit
            audit=format_audit(value['segment_prompt'],request['prompt_contract'])
            words=audit['detailed_description_words']
            explanation=' '.join(value.get('findings',[]))+' '+value.get('reason','')
            if not audit['within_normal_range'] and 'length departure:' not in explanation.lower():
                raise ValueError(f'Deterministic count: detailed_description has {words} English words, outside the 350-500 guidance. This is not a demand to lengthen it. Preserve supported prompt content; add a truthful "Length departure:" acknowledgment and evidence-based reason in findings. Do not claim it is within range or add unsupported details.')
        return result
    return validate


def install():
    from scene_harness import conditioning
    if getattr(conditioning.agent,'_explicit_contract_feedback',False):return
    original=conditioning.agent
    def corrected(folder,context,images,schema,instructions,validator,**kwargs):
        folder=Path(folder)
        # Existing bound requests are immutable. Failed stages are explicitly
        # archived before recovery; approved old stages are reused unchanged.
        request_path=folder/'request.json'
        adapted=(not request_path.exists() or json.loads(request_path.read_text()).get('execution_contract_feedback_policy')==POLICY)
        if folder.name in ('agent_preflight','agent_review') and adapted:
            context=dict(context,execution_contract_feedback_policy=POLICY)
            if folder.name=='agent_preflight':instructions+=AUTHOR
            else:instructions+='\nCover every supplied canonical object ID exactly once, including offscreen or uncertain ones; do not substitute original-only IDs for the full current object list.'
            validator=checked_validator(validator,folder.name)
        if folder.name=='agent_review' and (not request_path.exists() or
                json.loads(request_path.read_text()).get('motion_aggregation_feedback_policy')==MOTION_POLICY):
            context=dict(context,motion_aggregation_feedback_policy=MOTION_POLICY)
            instructions+=MOTION_REVIEW
            feedback=folder/'recovery_feedback.json'
            if feedback.exists():context['prior_contract_failure']=json.loads(feedback.read_text())
        return original(folder,context,images,schema,instructions,validator,**kwargs)
    corrected._explicit_contract_feedback=True
    conditioning.agent=corrected
