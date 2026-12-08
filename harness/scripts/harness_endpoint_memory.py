"""Prioritize the actual reference endpoint for segment identity retrieval."""
from copy import deepcopy
from pathlib import Path

POLICY = 'reference_endpoint_identity_v1'
INSTRUCTIONS = '''
ENDPOINT-FIRST SEGMENT CONTENT SELECTION:
Inspect the separately supplied reference_endpoint image FIRST to decide which
objects this segment is intended to show at its destination. Use endpoint_focus
object IDs and projected bounds as correspondence hints, not visibility truth:
the projection is coarse and does not resolve occlusion. Retrieve distinguishing
appearance for those identities from original/current RGB and permitted history.
Do not discard a known color merely because the object is absent from CURRENT RGB
or an earlier reference sample crosses the camera near plane. The endpoint image
supplies intended layout/visibility; it does not supply actual colors or materials.
Use the motion path/contact sheet only to supplement intermediate-only objects and
the prescribed movement. Do not copy all original objects or assert observed pose.
Keep reasoning and uncertainty in findings. Final prose is a short scene statement,
the exact movement, then only salient relevant attributes. Use a brief clause like
"Keep [object] [known attribute] whenever it returns to view" when correspondence
remains uncertain. Avoid long conditional inventories and accessory descriptions.
'''


def endpoint_focus(projection):
    rows = []
    for obj in projection['objects']:
        samples = obj.get('samples', obj.get('representative_samples', []))
        if not samples:
            continue
        last = max(samples, key=lambda x: x['frame'])
        if not obj.get('rendered_in_reference'):
            continue
        if last['status'] == 'potentially_visible':
            priority = 'endpoint'
        elif obj.get('first_visible_frame') is not None:
            priority = 'intermediate_only'
        else:
            continue
        rows.append(dict(object_id=obj['object_id'], priority=priority,
                         endpoint_frame=last['frame'], endpoint_status=last['status'],
                         endpoint_bbox_normalized=last.get('bbox_normalized')))
    return dict(policy=POLICY, objects=rows, occlusion_verified=False,
                interpretation='commanded reference projection hints; inspect actual endpoint image')


def install():
    from world_harness import view_memory as vm
    if getattr(vm, '_endpoint_memory_policy', None) == POLICY:
        return
    previous = vm.run_preflight
    previous_scoped = vm.scoped_context
    def scoped(context, scope):
        result = previous_scoped(context, scope)
        result['endpoint_focus'] = deepcopy(context['endpoint_focus'])
        return result
    def run(agent, seg, context, projection, current, reference, original_ids, memory):
        import av
        from world_harness.video_color import frame_image, ACCURATE
        video = Path(reference).parent/'reference.mp4'
        if vm.sha(video) != context['input_sha256']['reference.mp4']:
            raise ValueError('Endpoint video does not match the actual reference input')
        folder = Path(seg); folder.mkdir(parents=True, exist_ok=True)
        image_path = folder/'reference_endpoint.png'
        receipt_path = folder/'reference_endpoint.json'
        identity = dict(policy=POLICY, reference_sha256=vm.sha(video), frames=context['frames'])
        if receipt_path.exists():
            old = vm.read(receipt_path)
            if old['identity'] != identity or old['image_sha256'] != vm.sha(image_path):
                raise ValueError('Reference endpoint binding changed')
        else:
            count = 0; last = None
            with av.open(str(video)) as stream:
                for frame in stream.decode(video=0):
                    last = frame_image(frame, ACCURATE); count += 1
            if count != context['frames'] or last is None:
                raise ValueError('Reference endpoint frame count mismatch')
            last.save(image_path)
            vm.write(receipt_path, dict(identity=identity, frame_index=count-1,
                                       image_sha256=vm.sha(image_path)))
        enriched = dict(context, endpoint_focus=endpoint_focus(projection),
                        reference_endpoint_sha256=vm.sha(image_path))
        def call(stage, payload, images, schema, instructions, validator, **kwargs):
            images = list(images)
            if Path(stage).name in ('agent_memory', 'agent_preflight'):
                images.insert(1, ('reference_endpoint', image_path))
                payload = dict(payload, reference_endpoint_sha256=vm.sha(image_path))
                instructions += INSTRUCTIONS
            return agent(stage, payload, images, schema, instructions, validator, **kwargs)
        return previous(call, seg, enriched, projection, current, reference, original_ids, memory)
    vm.scoped_context = scoped
    vm.run_preflight = run
    vm._endpoint_memory_policy = POLICY
