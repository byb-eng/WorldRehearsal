import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from world_harness.reference_camera import continue_path,check,require_generation_contract
from world_harness.core import write,sha


class ReferenceCamera(unittest.TestCase):
    def setUp(self):
        self.old=np.repeat(np.eye(4)[None],4,axis=0)
        self.old[:,:3,:3]=Rotation.from_euler('y',np.array([0,10,20,30])[:,None],degrees=True).as_matrix()
        self.old[:,:3,3]=[1,2,3]
        self.task=np.repeat(np.eye(4)[None],4,axis=0)
        self.task[:,:3,:3]=Rotation.from_euler('y',np.array([0,4,8,12])[:,None],degrees=True).as_matrix()
        self.k=np.array([[700.,0,672],[0,700.,384],[0,0,1.]])

    def test_start_is_previous_reference_tail_and_task_motion_preserved(self):
        following=continue_path(self.old,self.task)
        np.testing.assert_array_equal(following[0],self.old[-1])
        np.testing.assert_allclose(np.linalg.inv(following[0])@following[-1],np.linalg.inv(self.task[0])@self.task[-1],atol=1e-12)
        self.assertTrue(check(self.old,following,self.k,self.k)['accepted'])

    def test_observed_pose_reset_is_rejected(self):
        following=continue_path(self.old,self.task);following[:,:3,3]+=[.1,0,0]
        self.assertFalse(check(self.old,following,self.k,self.k)['accepted'])

    def test_focal_length_change_is_rejected(self):
        following=continue_path(self.old,self.task);changed=self.k.copy();changed[0,0]*=.95
        self.assertFalse(check(self.old,following,self.k,changed)['accepted'])

    def test_submission_rechecks_actual_previous_camera_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'t001').mkdir();source=root/'t001/historical_camera.npz'
            np.savez(source,c2w=self.old,intrinsic=self.k)
            following=continue_path(self.old,self.task);record=check(self.old,following,self.k,self.k)
            record['sources']=[dict(path=str(source),sha256=sha(source))]
            path=root/'receipt.json';write(path,record)
            plan=dict(cameras=following.tolist(),reference_intrinsic=self.k.tolist())
            manifest=dict(reference_camera_continuity=dict(path=str(path),sha256=sha(path)))
            self.assertTrue(require_generation_contract(root,2,plan,manifest)['accepted'])
            np.savez(source,c2w=self.old+0.01,intrinsic=self.k)
            with self.assertRaisesRegex(ValueError,'source changed'):require_generation_contract(root,2,plan,manifest)

if __name__=='__main__':unittest.main()
