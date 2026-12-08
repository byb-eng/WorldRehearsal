"""Bounded malformed-tool retry and shared-anchor numerical recovery."""
from pathlib import Path
import inspect,time

def install():
    from world_harness import local_vlm as vlm
    from world_harness.core import read,write
    original=vlm.observe
    def observe(folder,task,images,context,config):
        folder=Path(folder);marker=folder/'validation_retry.json'
        if marker.exists():context=dict(context,validation_feedback=read(marker)['feedback'])
        try:return original(folder,task,images,context,config)
        except ValueError as error:
            if str(error)!='VLM box must be nonempty' or marker.exists():raise
            archive=folder/'invalid_observation';archive.mkdir(exist_ok=True)
            for p in list(folder.glob('*.json')):p.rename(archive/p.name)
            feedback='Previous observation returned an empty bbox. Inspect the same images again. Every bbox must satisfy 0 <= left < right <=1000 and 0 <= top < bottom <=1000. Omit an object if you cannot localize it; retain substantive observations. Do not invent coordinates.'
            write(marker,dict(feedback=feedback,at=time.time(),previous_error=str(error)))
            return original(folder,task,images,dict(context,validation_feedback=feedback),config)
    vlm.observe=observe
    from scene_harness import evidence,replay
    old=evidence.align
    source=inspect.getsource(old)
    needle='result=anchored_similarity(np.concatenate(sources),np.concatenate(targets),np.concatenate(holds),'
    assert source.count(needle)==1
    source=source.replace(needle,'result=anchored_similarity(sources[0],targets[0],holds[0],')
    ns=dict(evidence.__dict__);exec(compile(source,__file__,'exec'),ns);anchor_only=ns['align']
    def align(out,world,previous,policy):
        try:return old(out,world,previous,policy)
        except ValueError as error:
            if str(error)!='Invalid anchored scale' or previous is None:raise
            write(Path(out)/'invalid_multi_anchor_alignment.json',dict(error=str(error),recovery='Fit positive scale using spatially held-out pixels of the exact repeated first image only; keep its observed pose fixed.',at=time.time()))
            result=anchor_only(out,world,previous,policy)
            result.update(scale_fit_anchor_indices=[0],method='exact_shared_image_scale_recovery_v1',
                          secondary_anchor_excluded_from_scale=True)
            write(Path(out)/'alignment.json',result)
            return result
    evidence.align=align;replay.align=align
