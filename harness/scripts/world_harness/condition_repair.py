"""Durable pre-generation feedback. Never approve a failed guard or retry video quality."""
from pathlib import Path
import time,shutil
from .core import read,write,fingerprint,sha
POLICY='condition_feedback_v3'
class ConditionRepairDeferred(RuntimeError):pass
REPAIR_INSTRUCTIONS='''
A previous condition-building attempt failed. Use the attached SAME current image, reference, task and allowed memory, plus the explicit rejection feedback, to correct the actual conditions. Do not merely claim compliance, change approved=true, lower the audit standard, invent evidence, alter the camera, or delete a required task. Remove unsupported historical identity/activity descriptions from the model prompt; missing reliable correspondence does not require guessing it. Keep natural current subject activity separate from camera movement and do not freeze subjects. Correct malformed plan/scope fields according to their schema and the stated validator. Keep audit terminology in findings/reason. Use no tools. This is input repair BEFORE generation; it is not resampling a video.
'''
def archive(stage):
 stage=Path(stage);root=stage.parent/'condition_repair_history'/stage.name;root.mkdir(parents=True,exist_ok=True)
 index=0
 while (root/f'attempt_{index:03d}').exists():index+=1
 target=root/f'attempt_{index:03d}'
 if stage.exists():stage.rename(target)
 return target

def resilient_agent(base):
 def call(stage,payload,images,spec,instructions,validator,correction_budget=1):
  stage=Path(stage);statepath=stage.parent/(stage.name+'.repair_state.json')
  identity=fingerprint(dict(payload=payload,instructions=instructions,spec=spec))
  state=read(statepath) if statepath.exists() else dict(policy=POLICY,identity=identity,failures=[])
  if state['identity']!=identity:raise ValueError('Repair base input changed')
  for attempt in range(4):
   current=payload;policy=instructions
   if state['failures']:
    current=dict(payload,condition_repair=state['failures'][-1]);policy+=REPAIR_INSTRUCTIONS
   try:return base(stage,current,images,spec,policy,validator,correction_budget=correction_budget)
   except (ValueError,RuntimeError,TimeoutError) as error:
    if getattr(error,'tool_unavailable',False):raise
    message=str(error)
    if any(s in message.lower() for s in ('changed','stale','hash mismatch','signature','boundary','differs from','wrong generated')):raise
    # We only enter this wrapper at agent stages, never at model submission/output polling.
    result=read(stage/'result.json') if (stage/'result.json').exists() else None
    saved=archive(stage)
    state['failures'].append(dict(error=message,rejected_result=result,archive=str(saved),at=time.time()))
    write(statepath,state)
  write(stage.parent/'condition_repair_deferred.json',dict(policy=POLICY,stage=stage.name,error=state['failures'][-1]['error'],at=time.time()))
  raise ConditionRepairDeferred('Condition repair deferred after four agent attempts: '+stage.name)
 return call

def repair_authorship(once,agent,seg,context,scope,current,reference,original_ids,memory,profile):
 seg=Path(seg);statepath=seg/'prompt_repair_state.json'
 state=read(statepath) if statepath.exists() else dict(policy=POLICY,failures=[])
 for attempt in range(4):
  try:return once(agent,seg,context,scope,current,reference,original_ids,memory,profile=profile)
  except ValueError as error:
   if not any(s in str(error) for s in ('Scoped preflight blocked generation','Final prompt guard rejected conditions')):raise
   writer=read(seg/'agent_preflight/response.json')['result']
   guard=read(seg/'agent_prompt_guard/response.json')['result'] if (seg/'agent_prompt_guard/response.json').exists() else None
   feedback=dict(error=str(error),rejected_prompt=writer.get('segment_prompt'),preflight=writer,guard=guard,at=time.time())
   for name in ('agent_preflight','agent_prompt_guard'):
    p=seg/name
    if p.exists():archive(p)
    repair=seg/(name+'.repair_state.json')
    if repair.exists():
     dest=seg/'condition_repair_history'/name;dest.mkdir(parents=True,exist_ok=True)
     repair.rename(dest/f'wrapper_{time.time_ns()}.json')
   p=seg/'prompt_guard.json'
   if p.exists():p.rename(seg/'condition_repair_history'/f'prompt_guard_{time.time_ns()}.json')
   state['failures'].append(feedback);write(statepath,state)
 write(seg/'condition_repair_deferred.json',dict(policy=POLICY,stage='prompt_feedback',at=time.time(),reason=state['failures'][-1]))
 raise ConditionRepairDeferred('Condition repair deferred after four author/audit rounds')
