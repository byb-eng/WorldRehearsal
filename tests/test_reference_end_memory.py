import base64
from copy import deepcopy
import hashlib
import json
import unittest

from world_harness.reference_end_memory import compare_request, audit_events


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.png = b'bound input bytes'
        self.config = dict(position='return_end', tag='fixed',sha256=hashlib.sha256(self.png).hexdigest(),
                           png_base64=base64.b64encode(self.png).decode())
        self.base = dict(initial_sha256='initial',reference_sha256='reference',
                        fields=dict(seed='0',prompt='same prompt',extra_params=json.dumps(dict(wbench_first_frame_guide=True))))
        self.request = deepcopy(self.base)
        self.request['fields']['extra_params'] = json.dumps(dict(wbench_first_frame_guide=True,h3_image_memory=self.config))
        self.events = [dict(event='memory_encoded',tag='fixed',sha256=self.config['sha256'],rows=768,num_frames=56,canvas=[1024,768]),
            dict(event='memory_layout',tag='fixed',position_policy='return_end',memory_time=16.,last_target_time=16.,
                 first_target_time=0.,added_rows=768,used_len_before=10000,used_len_after=10768,old_positions_preserved=True)]

    def test_only_declared_condition_changes(self):
        self.assertEqual(compare_request(self.request,self.base,self.png),self.config)
        for key in ('seed','prompt'):
            bad=deepcopy(self.request);bad['fields'][key]='changed'
            with self.assertRaises(ValueError): compare_request(bad,self.base,self.png)
        bad=deepcopy(self.request);bad['reference_sha256']='another video'
        with self.assertRaises(ValueError): compare_request(bad,self.base,self.png)
        with self.assertRaises(ValueError): compare_request(self.request,self.base,b'different bytes')

    def test_independent_or_first_position_is_not_endpoint(self):
        self.assertTrue(all(audit_events(self.events,self.config).values()))
        for key,value in [('position_policy','independent'),('memory_time',0.),('last_target_time',float('nan')),
                          ('added_rows',767),('used_len_after',10000),('old_positions_preserved',False)]:
            bad=deepcopy(self.events);bad[1][key]=value
            self.assertFalse(all(audit_events(bad,self.config).values()),key)

    def test_wrong_request_or_incomplete_evidence_rejected(self):
        for bad in ([],self.events[:1],self.events[1:]):
            self.assertFalse(all(audit_events(bad,self.config).values()))
        for i,key,value in [(0,'sha256','other'),(0,'tag','other'),(1,'tag','other'),(0,'num_frames',22)]:
            bad=deepcopy(self.events);bad[i][key]=value
            self.assertFalse(all(audit_events(bad,self.config).values()))


if __name__ == '__main__': unittest.main()
