import fcntl
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from far_background import sha
from far_state import Manager,StageBusy
from far_geometry import selected_layers,apply_recipe
from far_agent import decide,read,write
from far_runtime import attach

class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.image=self.root/'initial.png';cv2.imwrite(str(self.image),np.full((80,120,3),128,np.uint8))
        self.mask=self.root/'mask.png';cv2.imwrite(str(self.mask),np.ones((80,120),np.uint8)*255)
        self.asset=self.root/'geometry.npz';self.xyz=np.array([[-1.,0,3],[0,0,3],[0,1,3],[1,1,3]])
        self.faces=np.array([[0,1,2],[1,3,2]],np.int32)
        np.savez(self.asset,xyz=self.xyz,faces=self.faces,face_partition=np.array([0,1]),face_gray=np.array([146,218],np.uint8),edge_faces=self.faces.copy())
        self.world=dict(source=str(self.root),objects=dict(o=dict(label='mountain',geometry=dict(path=str(self.asset),sha256=sha(self.asset)),
            initial_mask=dict(path=str(self.mask)),transform=np.eye(4).tolist(),visible=True)))
        scale=self.root/'scale.json';write(scale,dict(D_in_existing_world=3.))
        self.settings=dict(policy='far_background_v2_harness',alpha=.2,scale_report=dict(path=str(scale),sha256=sha(scale)))
        self.calls=0
        def agent(folder,rows,images,context,**kwargs):
            self.calls+=1
            return dict(objects=[dict(key=k,role='distant_terrain' if v['label']=='mountain' else 'local',scale_support=v['label']!='mountain',
                isolated_support=True,no_task_interaction=True,reason='Synthetic test evidence') for k,v in rows.items()])
        self.agent=agent;self.manager=Manager(self.root/'run',self.settings,self.agent)
    def tearDown(self):self.temp.cleanup()
    def test_resume_no_second_agent_or_rescale(self):
        first,state=self.manager.prepare(self.world,self.image,{'caption':'test'})
        resumed=Manager(self.root/'run',self.settings,self.agent)
        second,state2=resumed.prepare(self.world,self.image,{'caption':'test'})
        self.assertEqual(self.calls,1);self.assertEqual(first,second);self.assertEqual(state['scale'],state2['scale'])
    def test_new_support_does_not_modify_old_recipe(self):
        first,state=self.manager.prepare(self.world,self.image,{})
        later=deepcopy(self.world);later['objects']['new']=deepcopy(later['objects']['o']);later['objects']['new']['label']='building'
        second,state2=self.manager.prepare(later,self.image,{})
        self.assertEqual(self.calls,1)  # A new ordinary building needs no far-role call.
        for k in first:self.assertEqual(first[k],second[k])
        self.assertEqual(state['scale'],state2['scale'])
        self.assertIsNone(next(v for k,v in second.items() if k.startswith('new_'))['recipe'])
    def test_explicit_entity_inherits_frozen_recipe(self):
        self.world['objects']['o']['entity_id']='verified-mountain'
        first,_=self.manager.prepare(self.world,self.image,{})
        later=deepcopy(self.world);later['objects']['new']=deepcopy(later['objects']['o'])
        second,_=self.manager.prepare(later,self.image,{})
        new=next(v for k,v in second.items() if k.startswith('new_'))
        self.assertEqual(new['recipe'],next(iter(first.values()))['recipe'])
        self.assertEqual(new['status'],'inherited_verified_entity_id')
    def test_mixed_partition_keeps_local_faces(self):
        with np.load(self.asset) as z:data={k:z[k] for k in z.files}
        local=selected_layers(data,np.array([False,True]),np.eye(4))
        far=selected_layers(data,np.array([True,False]),np.eye(4))
        transformed=apply_recipe(far,dict(anchor=np.eye(4).tolist(),factor=20))
        for v,f,g in local:np.testing.assert_array_equal(v[f],self.xyz[self.faces[1:]])
        self.assertTrue(all(np.allclose(v[f],20*self.xyz[self.faces[:1]]) for v,f,_ in transformed))
        self.assertTrue(all(len(v)==3 for v,_,_ in local+transformed))
    def test_missing_updated_partition_metadata_abstains(self):
        del self.world['objects']['o']['initial_mask']
        items,_=self.manager.prepare(self.world,self.image,{})
        self.assertEqual(self.calls,0);self.assertIsNone(next(iter(items.values()))['recipe'])
    def test_lock_is_nonblocking(self):
        with (self.manager.folder/'state.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(StageBusy):self.manager.prepare(self.world,self.image,{})
    def test_transport_failure_not_retried_on_resume(self):
        folder=self.root/'agent';rows={'one':dict(label='mountain')}
        with patch('harness_ablation_agent.infer',side_effect=RuntimeError('synthetic transport failure')) as call:
            a=decide(folder,rows,[('image',self.image)],{},timeout=.1)
            b=decide(folder,rows,[('image',self.image)],{},timeout=.1)
            self.assertEqual(call.call_count,1);self.assertEqual(a,b)
            self.assertEqual(a['objects'][0]['role'],'uncertain')
    def test_zero_stage_budget_continues_without_agent(self):
        settings=dict(self.settings,stage_timeout_seconds=0)
        manager=Manager(self.root/'budget',settings,self.agent)
        items,_=manager.prepare(self.world,self.image,{})
        self.assertEqual(self.calls,0);self.assertIsNone(next(iter(items.values()))['recipe'])
    def test_real_partition_runtime_and_fallback(self):
        prov=dict(anchor=np.eye(4).tolist(),image=dict(path=str(self.image),sha256=sha(self.image)),
            world_transform=np.eye(4).tolist(),regions=[dict(partition_id=0,label='mountain',mask_ids=['a']),dict(partition_id=1,label='building',mask_ids=['b'])],
            masks={k:dict(path=str(self.mask),sha256=sha(self.mask)) for k in ['a','b']})
        write(self.manager.provenance/(sha(self.asset)+'.json'),prov)
        from types import SimpleNamespace
        def renderer(world,cache,width,height):
            Path(cache).mkdir(parents=True,exist_ok=True)
            return SimpleNamespace(layers=[],depth=lambda v,f,p:v)
        result=attach(renderer,self.world,self.root/'cache',120,80,self.manager,self.image,{},np.eye(4)[None])
        local=[v[f] for v,f,g in result.layers if np.allclose(v[f],self.xyz[self.faces[1:]])]
        far=[v[f] for v,f,g in result.layers if np.allclose(v[f],20*self.xyz[self.faces[:1]])]
        self.assertTrue(local and far)
        for v in local:np.testing.assert_array_equal(v,self.xyz[self.faces[1:]])
        for v in far:np.testing.assert_allclose(v,20*self.xyz[self.faces[:1]])
        with (self.manager.folder/'state.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fallback=attach(renderer,self.world,self.root/'busy_cache',120,80,self.manager,self.image,{})
            self.assertEqual(fallback.layers,[])
            self.assertFalse(read(self.root/'busy_cache/far_background_deferred.json')['generation_blocked'])
    def test_controller_hook_preserves_backend_order_and_no_detached_launch(self):
        from far_entry import run_entry
        controller=self.root/'controller.py';runroot=self.root/'controller_root';runroot.mkdir()
        write(runroot/'controller_config.json',dict(task_case=str(self.root/'task')))
        controller.write_text('from scene_harness import run, autonomous\nrun.run('+repr(str(runroot))+', prepare_only=True)\nautonomous.run('+repr(str(runroot))+', 2)\n')
        events=[]
        def configured(root,prepare_only=False):events.append('configure')
        def advance(root,through):events.append('existing_backend')
        with patch('scene_harness.run.run',configured),patch('scene_harness.autonomous.run',advance),patch('far_entry.install',side_effect=lambda *a:events.append('far_install')):
            run_entry(controller,[])
        self.assertEqual(events,['configure','far_install','existing_backend'])
        controller.write_text('from scene_harness import run\nrun.run('+repr(str(runroot))+')\n')
        with patch('scene_harness.run.run',configured),self.assertRaises(ValueError):run_entry(controller,[])

if __name__=='__main__':unittest.main()
