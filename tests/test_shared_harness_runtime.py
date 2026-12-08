import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from world_harness.core import sha, write
from shared_harness_runtime import bind_foreground_task, foreground_hooks


class CommonRuntimeTests(unittest.TestCase):
    def test_historical_image_rejected_at_scope_and_transport(self):
        from world_harness import view_memory
        from historical_image_policy import reject_conditioning_request, reject_generation_memory
        self.assertEqual(view_memory.scope_schema([])['properties']['use_image_memory'],
                         dict(type='boolean',const=False))
        for model in ('h3','ltx','wan22','wan13','nano'):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):reject_generation_memory('/tmp/history.png')
                with self.assertRaises(ValueError):reject_conditioning_request(dict(memory_image='/tmp/history.png'))
                with self.assertRaises(ValueError):reject_conditioning_request(dict(use_image_memory=True))
                reject_generation_memory(None)
        import shared_h3_transport
        with self.assertRaisesRegex(ValueError,'agent-only'):
            shared_h3_transport.run_job('/tmp/not_a_run',1,memory='/tmp/history.png')

    def test_agent_can_still_retrieve_history(self):
        from scene_harness.conditioning import select_memory
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/'history.png';Image.new('RGB',(2,2),'red').save(image)
            memory=dict(segment=0,memory_eligible=True,object_ids=['kettle'],
                        commanded_pose=np.eye(4).tolist(),path=str(image),sha256=sha(image),pose_chain_consistent=True)
            world=dict(objects={'kettle':dict(identity_roots=['kettle'])})
            selected,match=select_memory([memory],world,np.eye(4),1)
            self.assertEqual(selected['path'],str(image))
            self.assertTrue(match)

    def test_binding_keeps_clock_and_global_roles_but_removes_duplicate_render(self):
        cameras = np.repeat(np.eye(4)[None], 5, 0).tolist()
        role = dict(object_id='held_part', role='camera_attached')
        actor = dict(motion_roles=[role], segments=[dict(species='none', roots=[[0,0,0]]*5, motion_roles=[role])])
        task = dict(segments=[dict(cameras=cameras)])
        receipt = dict(ready=True, motion_ready=True, locomotion='view_forward', components=[])
        new_task, new_actor = bind_foreground_task({}, task, actor, receipt)
        self.assertEqual(new_task['segments'][0]['cameras'], cameras)
        self.assertEqual(new_actor['motion_roles'], [role])
        self.assertEqual(new_actor['segments'][0]['motion_roles'], [])
        self.assertEqual(actor['segments'][0]['motion_roles'], [role])

    def test_unresolved_does_not_become_valid_task(self):
        with self.assertRaisesRegex(ValueError, 'Unresolved'):
            bind_foreground_task({}, {}, {}, dict(ready=False, motion_ready=False))

    def test_foreground_compositor_and_prompt_and_update_share_contract(self):
        from scene_harness import live, conditioning
        from wbench_harness import lastframe_masks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.zeros((4,6,3), np.uint8)).save(root/'initial.png')
            mask = np.zeros((4,6),np.uint8); mask[:, :2] = 255
            Image.fromarray(mask).save(root/'foreground_mask.png')
            components = [dict(name='hand and held lantern', query='hand', evidence='visible in RGB')]
            receipt = dict(ready=True, motion_ready=True, locomotion='view_forward', components=components,
                           image_sha256=sha(root/'initial.png'), alpha_sha256=sha(root/'foreground_mask.png'))
            write(root/'receipt.json', receipt)
            task = dict(first_person_contract=dict(locomotion='view_forward', components=[c['name'] for c in components]))
            captured = []
            def agent(stage, payload, images, schema, instructions, validator, **kw):
                captured.append((payload, images, instructions))
                return {'result': 'preserved original author'}
            with patch.object(live, 'reference_frame', return_value=np.full((4,6), 240, np.uint8)), \
                 patch.object(conditioning, 'agent', side_effect=agent), \
                 patch.object(lastframe_masks, 'INSTRUCTIONS', lastframe_masks.INSTRUCTIONS):
                foreground_hooks(root, task, root/'initial.png')
                frame = live.reference_frame(None, np.eye(4))
                self.assertTrue(np.all(frame[:,:2] == 176))
                self.assertTrue(np.all(frame[:,2:] == 240))
                images = [('retrieved_memory', root/'initial.png')]
                result = conditioning.agent('agent_preflight', {'memory':'retained'}, images, {}, 'existing prompt policy', None)
                self.assertEqual(result['result'], 'preserved original author')
                self.assertEqual(captured[0][0]['memory'], 'retained')
                self.assertEqual(captured[0][1], images)
                self.assertIn('hand and held lantern', captured[0][2])
                self.assertIn('hand and held lantern', lastframe_masks.INSTRUCTIONS)

    def test_different_receipt_cannot_be_applied_to_an_old_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.zeros((2,2),np.uint8)).save(root/'foreground_mask.png')
            Image.fromarray(np.zeros((2,2,3),np.uint8)).save(root/'initial.png')
            write(root/'receipt.json', dict(ready=True, motion_ready=True, locomotion='view_forward', components=[],
                alpha_sha256=sha(root/'foreground_mask.png'), image_sha256=sha(root/'initial.png')))
            with self.assertRaisesRegex(ValueError, 'not compiled'):
                foreground_hooks(root, {}, root/'initial.png')

    def test_native_ltx_collection_keeps_true_129th_frame(self):
        import av
        from scene_harness.live import collect
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'t001'; output=folder/'output'
            output.mkdir(parents=True)
            video=output/'generated.mp4'
            with av.open(str(video),'w') as container:
                stream=container.add_stream('libx264',rate=24)
                stream.width=32;stream.height=32;stream.pix_fmt='yuv420p'
                for i in range(129):
                    frame=av.VideoFrame.from_ndarray(np.full((32,32,3),i,np.uint8),format='rgb24')
                    for packet in stream.encode(frame):container.mux(packet)
                for packet in stream.encode():container.mux(packet)
            write(output/'complete.json',dict(sha256=sha(video)))
            write(folder/'plan.json',dict(frames=129,fps=24,scene_revision='test'))
            write(folder/'input/manifest.json',{})
            write(root/'config.json',dict(videos=[]))
            collect(root,1)
            result=json.loads((root/'config.json').read_text())
            self.assertEqual(result['videos'][0]['frames'],129)
            self.assertGreater(np.asarray(Image.open(folder/'last.png')).mean(),125)
            write(folder/'plan.json',dict(frames=124,fps=24,scene_revision='test'))
            with self.assertRaisesRegex(ValueError,'Unexpected generation shape'):
                collect(root,1)


if __name__ == '__main__':
    unittest.main()
