"""Evidence-indexed semantic state. Frame ticks are episode time, not wall time."""
from copy import deepcopy
from .core import fingerprint


def empty_ledger():
    return dict(schema_version=1, timebase='decoded_frame_boundary', fps=24, clock=0, events=[])


def append_event(ledger, event):
    required={'id','entity','property','status','value','effective_at','known_at','evidence'}
    if not required <= set(event): raise ValueError('Incomplete semantic event')
    if any(not isinstance(event[k],str) or not event[k] for k in ['id','entity','property']):
        raise ValueError('Nonempty event/entity/property required')
    if event['status'] not in ['accepted','unknown','requested','predicted']:
        raise ValueError('Unsupported epistemic status')
    if any(type(event[k]) is not int or not 0 <= event[k] <= ledger['clock'] for k in ['effective_at','known_at']):
        raise ValueError('Event time outside episode clock')
    if event['known_at'] < event['effective_at']: raise ValueError('Future outcomes cannot be observations')
    if not isinstance(event['evidence'],dict) or not event['evidence'].get('sha256') or not event['evidence'].get('source'):
        raise ValueError('Evidence source and hash required')
    fingerprint(event)
    for old in ledger['events']:
        if old['id']==event['id']:
            if old!=event: raise ValueError('Event ID reused with changed evidence')
            return
    if event.get('supersedes'):
        old=next((e for e in ledger['events'] if e['id']==event['supersedes']),None)
        if (old is None or (old['entity'],old['property'])!=(event['entity'],event['property'])
            or old['known_at']>event['known_at'] or old['effective_at']>event['effective_at']
            or event['status'] not in ['accepted','unknown']):
            raise ValueError('Invalid state correction')
    ledger['events'].append(deepcopy(event))


def snapshot(ledger, at=None, known_at=None):
    at=ledger['clock'] if at is None else at
    known_at=at if known_at is None else known_at
    if any(type(t) is not int or not 0 <= t <= ledger['clock'] for t in [at,known_at]):
        raise ValueError('Invalid snapshot cutoff')
    events=[e for e in ledger['events'] if e['effective_at']<=at and e['known_at']<=known_at
            and e['status'] in ['accepted','unknown']]
    superseded={e['supersedes'] for e in events if e.get('supersedes')}
    grouped={}
    for e in events:
        if e['id'] not in superseded: grouped.setdefault((e['entity'],e['property']),[]).append(e)
    result={}
    for (entity,prop), rows in sorted(grouped.items()):
        latest=max(e['effective_at'] for e in rows)
        rows=[e for e in rows if e['effective_at']==latest]
        values={fingerprint([e['status'],e['value']]) for e in rows}
        status=rows[0]['status'] if len(values)==1 else 'conflict'
        result.setdefault(entity,{})[prop]=dict(status=status,
            value=deepcopy(rows[0]['value']) if status=='accepted' else None,
            effective_at=latest, evidence_ids=[e['id'] for e in rows])
    return result


def state_signature(facts):
    # Visibility is a view observation, not an object's persistent state.
    return fingerprint({obj:{k:dict(status=v['status'],value=v['value']) for k,v in props.items()
                             if k!='visibility'} for obj,props in facts.items()
                        if any(k!='visibility' for k in props)})


def uncertain(facts):
    return any(v['status']!='accepted' for props in facts.values() for k,v in props.items() if k!='visibility')
