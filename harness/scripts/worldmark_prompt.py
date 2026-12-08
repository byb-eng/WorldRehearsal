"""Task/phase/reference-aware prompts; projections are not visual observations."""
from pathlib import Path
import hashlib
import time
import numpy as np
from world_harness.core import read, write, sha

VERSION = 'worldmark_task_phase_view_v2'
ACTION = {'W':'move forward', 'S':'move backward', 'A':'translate left',
          'D':'translate right', 'L':'turn left', 'R':'turn right'}
INVERSE = {'W':'S','S':'W','A':'D','D':'A','L':'R','R':'L'}


def projected_views(world, reference, cache):
    """Rasterize known object meshes; no generated pixels are labelled by this."""
    from world_harness.scene import BundleRenderer
    renderer = BundleRenderer(world, cache)
    root = Path(world['source'])
    poses = np.load(reference/'camera.npz')['c2w']
    objects = []
    for oid, obj in world['objects'].items():
        if not obj['visible']:
            continue
        geom = np.load(root/obj['geometry']['path'])
        tr = np.asarray(obj['transform'])
        objects.append((oid, obj['label'], geom['xyz']@tr[:3,:3].T+tr[:3,3], geom['faces']))
    views = []
    for frame in [0, len(poses)//2, len(poses)-1]:
        nearest = np.full((1536,2688),np.inf,dtype=np.float32)
        owner = np.full(nearest.shape,-1,dtype=np.int32)
        for j, (_, _, xyz, faces) in enumerate(objects):
            depth = renderer.depth(xyz,faces,poses[frame])
            visible = np.isfinite(depth)&(depth<nearest)
            nearest[visible] = depth[visible];owner[visible] = j
        counts = np.bincount(owner[owner>=0],minlength=len(objects))
        views.append(dict(frame=frame,objects=[dict(id=o[0],label=o[1],pixels=int(counts[j]))
                     for j,o in enumerate(objects) if counts[j]>=64]))
    return dict(basis='occlusion-aware projection of frozen coarse meshes at commanded poses; not observed generated-camera pose or semantic detection',
                current_observation_semantics_verified=False,views=views)


def compile_prompt(plan, chunk, projection, coverage, memory):
    key=chunk['key'];phase=chunk['key_index'];within=sum(c['key_index']==phase and c['index']<=chunk['index'] for c in plan['chunks'])
    phase_total=sum(c['key_index']==phase for c in plan['chunks'])
    reversal=phase>0 and INVERSE[plan['keys'][phase-1]]==key
    sequence='; then '.join(ACTION[k] for k in plan['keys'])
    if reversal:
        relation=('This is the return leg: reverse the preceding camera '+
                  ('rotation' if key in 'LR' else 'translation')+
                  ' along the same route, progressively revealing previously visited surroundings.')
    elif phase==0:
        relation='This is the initial outbound leg.'
    else:
        relation='This is the next leg, starting from the position and orientation reached by the previous leg.'
    if within>1:
        relation+=' Continue the leg already underway; do not start its motion over.'
    amount=chunk['frames']/chunk['fps']
    motion={
        'W':'Translate straight forward without turning; nearby stationary surfaces expand and pass toward the image edges.',
        'S':'Translate straight backward without turning; nearby stationary surfaces recede toward the image center. Keep facing the same direction.',
        'A':'Translate sideways to the left without panning; stationary scenery shifts right with depth-dependent parallax.',
        'D':'Translate sideways to the right without panning; stationary scenery shifts left with depth-dependent parallax.',
        'L':'Rotate the camera left in place; stationary scenery sweeps right, revealing space on the left.',
        'R':'Rotate the camera right in place; stationary scenery sweeps left, revealing space on the right.'}[key]
    if key in 'LR':
        motion+=f" The reference commands about {plan['yaw_degrees_per_second']*amount:.1f} degrees over this segment, not a small oscillating pan."
    start,middle,end=projection['views']
    def labels(rows):return ', '.join(sorted({r['label'] for r in rows})) or 'no reliable known-object surface'
    ids0={r['id'] for r in start['objects']};ids1={r['id'] for r in end['objects']}
    leaving=[r for r in start['objects'] if r['id'] not in ids1]
    entering=[r for r in end['objects'] if r['id'] not in ids0]
    visibility=f"The coarse reference projects {labels(start['objects'])} at the start and {labels(end['objects'])} at the end."
    if leaving:visibility+=' Expected to leave the reference view: '+labels(leaving)+'.'
    if entering:visibility+=' Expected to enter the reference view: '+labels(entering)+'.'
    visibility+=' These are geometric predictions, not a description of the actual current photograph. Use <Picture 1> for what is really visible; let objects leave naturally.'
    fractions=[r['known_fraction'] for r in coverage]
    sparse=any(v<.01 for v in fractions)
    space=('The reference has regions with no known scene surfaces. Continue the outdoor/indoor setting and materials from the current photograph into plausible unseen space; '
           'a blank reference region is unknown space, not an empty white room. ' if sparse else '')
    memory_text=('The additional historical image records an earlier view near the intended destination. Recover its persistent identity only as camera motion reveals that area. '
                 'It is not a replacement frame or a second scene to slide, wipe, dissolve or paste into the current image. Preserve one continuous scene and current dynamic activity.' if memory else
                 'There is no extra historical image in this request. Preserve identity through the current photograph and the ongoing shot.')
    prompt=(f'Generate one continuous photographic shot of {amount:.3f} seconds, beginning exactly at <Picture 1>.\n'
            f'Full camera task: {sequence}. Current leg {phase+1}/{len(plan["keys"])}, segment {within}/{phase_total} of this leg. Execute only this segment now. {relation}\n'
            f'Camera motion: {motion} Follow <Video 1> continuously, without reversing or re-centering the original subject.\n'
            f'Current view and expected visibility: {visibility}\n'
            f'Reference interpretation: gray shapes constrain coarse geometry; black grid lines are only a coordinate aid. Preserve photographic textures. {space}'
            'Do not depict the grid, white scaffold walls or gray proxy surfaces as real scenery.\n'
            f'History: {memory_text}\n'
            'Preserve the ongoing activity of any visible actors independently of camera motion; static proxy meshes do not require them to freeze or follow the camera.\n'
            'The following original caption describes the starting scene and its identity, not a requirement to keep its original framing or every named object visible in this segment.\n'
            'Original scene caption (verbatim):\n'+plan['caption']+'\n')
    return prompt,dict(version=VERSION,task=plan['keys'],leg=phase+1,segment_in_leg=within,
                       return_leg=reversal,sparse_reference=sparse,memory=bool(memory),
                       visibility=projection,coverage=coverage,caption_verbatim=True,
                       prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


def agent_selected(config,plan,chunk):
    if not config.get('enabled'):return False
    allowlist=config.get('segment_allowlist')
    return allowlist is None or chunk['index']+1 in allowlist.get(plan['case'],[])


def prepare_prompt(root, plan, chunk, seg, memory):
    """Frozen inputs always win on reconnect; only unseen inputs receive v2."""
    text=seg/'input/prompt.txt'
    if text.exists():
        if not (seg/'prompt_compilation.json').exists():
            write(seg/'prompt_compilation.json',dict(version='legacy_v1_frozen',
                prompt_sha256=sha(text),preserved_existing_input=True))
        return text.read_text()
    if any((seg/'output'/name).exists() for name in ['request.json','job.json','submitting.json']):
        raise ValueError('Submitted segment has no frozen input prompt; do not reconstruct or resubmit')
    started=time.perf_counter()
    world=read(seg.parent/'world.json')
    views=projected_views(world,seg/'reference',seg/'reference/cache')
    prompt,record=compile_prompt(plan,chunk,views,read(seg/'reference/reference_manifest.json')['coverage'],memory)
    config=Path(root)/'agent_config.json'
    if config.exists() and agent_selected(read(config),plan,chunk):
        from worldmark_visual_agent import request_agent, assemble_prompt, VERSION as AGENT_VERSION
        try:
            result,receipt=request_agent(root,plan,chunk,seg,memory,record)
            prompt=assemble_prompt(result,plan,chunk,memory)
            record.update(version=AGENT_VERSION,agent=receipt)
        except Exception as error:
            # Bounded failure fallback keeps the model queue moving, explicitly
            # distinguished from actual visual-agent results in every manifest.
            record.update(version=VERSION+'_agent_fallback',agent_error=repr(error))
            write(seg/'agent_failure.json',dict(error=repr(error),at=time.time()))
    record['prompt_sha256']=hashlib.sha256(prompt.encode()).hexdigest()
    record.update(current_image_sha256=sha(seg/'input/initial.png'),reference_sha256=sha(seg/'input/reference.mp4'),
                  compiler_sha256=sha(__file__),world_sha256=sha(seg.parent/'world.json'),
                  compile_seconds=time.perf_counter()-started)
    write(seg/'prompt_compilation.json',record)
    return prompt
