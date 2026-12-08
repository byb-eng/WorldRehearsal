"""Wire-schema compatibility only; preserve frozen WBench selection semantics."""
def install():
    from wbench_harness import policy
    if getattr(policy.schema,'h3_wire_compat',False):return
    schema,select=policy.schema,policy.select
    def wire_schema():
        value=schema()
        value['properties']['subject_ids'].pop('uniqueItems',None)
        return value
    def checked(value,context):
        from world_harness.integrated import strict
        strict(value,wire_schema())
        if not value['reason']:
            raise ValueError('Selection reason must be nonempty')
        if len(value['subject_ids'])!=len(set(value['subject_ids'])):
            raise ValueError('Subject IDs must be unique')
        objects=context['objects']
        if any(key not in objects or not objects[key].get('visible',True) for key in value['subject_ids']):
            raise ValueError('Actor selection must refer to visible measured world objects')
        if context['motion']['perspective']=='first_person':
            if value['proxy']!='none' or value['subject_ids'] or value['support']!='none':
                raise ValueError('First-person navigation must not acquire a visible protagonist')
        elif value['ready'] and (value['proxy']=='none' or not value['subject_ids']):
            raise ValueError('Third-person navigation needs an observed subject anchor')
        if value['proxy'] in ('human','cat','horse','vehicle') and value['support']!='ground':
            raise ValueError('Ground rigs require ground support')
        return value
    def routed(case,turn,model,world,image,output):
        from pathlib import Path
        from scene_harness.agent_config import ensure
        Path(output).mkdir(parents=True,exist_ok=True)
        ensure(output)
        return select(case,turn,model,world,image,output)
    wire_schema.h3_wire_compat=True
    policy.schema=wire_schema;policy.validate=checked;policy.select=routed
