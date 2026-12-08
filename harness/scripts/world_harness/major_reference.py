"""Bounded candidate evidence for major scene objects, without category bans."""
import re
import numpy as np


def words(text):
    return {w.rstrip('s') for w in re.findall(r'[a-z]+',text.lower()) if len(w)>2 and w not in {'the','and','with','from','near','along','visible','foreground','background','left','right','behind'}}


def shortlist(candidates, masks, anchors, per_anchor=5, requested_queries=(), recovery_round=0, previous_ids=()):
    """Rank existing masks by anchor location + query relevance, then deduplicate.

    This only bounds evidence volume. The visual agent makes the selection and
    can ask SAM for an absent major object. No low-score threshold or vehicle ban.
    """
    chosen={i for i,c in enumerate(candidates) if c['id'] in previous_ids};rankings={}
    for anchor in anchors:
        box=anchor['bbox_normalized'];terms=words(anchor['query']+' '+anchor['label'])
        scores=[]
        for i,(row,mask) in enumerate(zip(candidates,masks)):
            h,w=mask.shape;x0,y0,x1,y1=box
            a,b,c,d=int(x0*w),int(y0*h),int(np.ceil(x1*w)),int(np.ceil(y1*h))
            overlap=float(mask[b:d,a:c].sum());area=float(mask.sum())
            if not overlap:continue
            boxarea=max(1,(c-a)*(d-b));iou=overlap/max(1,area+boxarea-overlap)
            semantic=bool(terms & words(row['label']+' '+row['candidate'].get('prompt','')))
            score=2.*iou+float(semantic)+.05*row['candidate']['score']
            scores.append((score,i))
        ranked=sorted(scores,reverse=True);picked=[]
        for _,i in ranked:
            if any(np.logical_and(masks[i],masks[j]).sum()/max(1,np.logical_or(masks[i],masks[j]).sum())>.9 for j in picked):continue
            picked.append(i)
            if len(picked)>=per_anchor:break
        rankings[anchor['id']]=[candidates[i]['id'] for i in picked];chosen.update(picked)
    requested={}
    # A repair requested by the visual reviewer must remain visible even when
    # the earlier anchor inventory did not contain that object. Otherwise a
    # successful SAM repair is hidden and the agent asks for it indefinitely.
    for query in requested_queries:
        terms=words(query)
        ranked=sorted((i for i,r in enumerate(candidates)
                       if terms and terms<=words(r['label']+' '+r['candidate'].get('prompt',''))),
                      key=lambda i:candidates[i]['candidate']['score'],reverse=True)
        if recovery_round and ranked:
            # High-scoring duplicates often all cover one side of a street.
            # Show spatially diverse masks, then rotate through unseen candidates.
            spatial={}
            for i in ranked:
                y,x=np.nonzero(masks[i]);h,w=masks[i].shape
                if len(x):spatial.setdefault((min(3,int(x.mean()/w*4)),min(2,int(y.mean()/h*3))),i)
            offset=((recovery_round-1)*12)%len(ranked)
            ranked=list(dict.fromkeys(ranked[:3]+list(spatial.values())+ranked[offset:]+ranked[:offset]))
        picked=[]
        for i in ranked:
            if any(np.logical_and(masks[i],masks[j]).sum()/max(1,np.logical_or(masks[i],masks[j]).sum())>.9 for j in picked):continue
            picked.append(i)
            if len(picked)>=(24 if recovery_round else min(3,per_anchor)):break
        requested[query]=[candidates[i]['id'] for i in picked];chosen.update(picked)
    ids=sorted(chosen)
    return [candidates[i] for i in ids],[masks[i] for i in ids],dict(
        original_candidate_count=len(candidates),presented_candidate_count=len(ids),
        rankings=rankings,requested_query_candidates=requested,
        policy='location_and_query_shortlist_not_final_selection')
