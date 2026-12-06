import base64
import json
import struct
import unittest
from uuid import uuid4

import numpy as np
import rtc_wire as wire


class RTCWireTests(unittest.TestCase):
    def setUp(self):
        self.parent, self.eid, self.gid, self.cid = [str(uuid4()) for _ in range(4)]
        self.actions = np.linspace(-1,1,300,dtype=np.float32).reshape(50,6).tolist()
        self.image = base64.b64encode(b"\xff\xd8\xff\xe0JFIFpayload\xff\xd9").decode()
        self.body = dict(chunk_id=self.cid, group_id=self.gid,episode_id=self.eid,source="synthetic",
                         execution_mode="rtc_guided", task="放置方块", state=[0.,1.,2.,3.,4.,5.],
                         head_jpeg=self.image,wrist_jpeg=self.image,rtc=dict(horizon=25,delay=3,
                         parent_chunk_id=self.parent,prev_chunk_left_over=self.actions[-12:]))
        self.reply = dict(execution_steps=50, execution_mode="rtc_guided",chunk_id=self.cid,
                          policy_version="full-test",actions=self.actions,model_actions=self.actions[::-1])

    def resolve(self, parent, eid, gid):
        return self.actions if (parent,eid,gid) == (self.parent,self.eid,self.gid) else None

    def test_training_hash_reference_and_deterministic_retries(self):
        body_copy=json.loads(json.dumps(self.body))
        frame=wire.pack_request(self.body,"/sample_chunk")
        self.assertEqual(frame,wire.pack_request(self.body,"/sample_chunk"))
        self.assertEqual(self.body,body_copy)
        self.assertEqual(wire.unpack_request(frame,"/sample_chunk",self.resolve),self.body)
        self.assertEqual(wire._parts(frame,b"GRC1")[3],b"")
        wrong=dict(self.body,episode_id=str(uuid4()))
        with self.assertRaises(ValueError):
            wire.unpack_request(wire.pack_request(wrong,"/sample_chunk"),"/sample_chunk",self.resolve)
        corrupt=dict(self.body,rtc=dict(self.body["rtc"],prev_chunk_left_over=self.actions[:12]))
        with self.assertRaisesRegex(ValueError,"suffix differs"):
            wire.unpack_request(wire.pack_request(corrupt,"/sample_chunk"),"/sample_chunk",self.resolve)

    def test_inline_stateless_prefix_and_first_sample(self):
        inline=wire.pack_request(self.body,"/probe")
        self.assertEqual(wire.unpack_request(inline,"/probe"),self.body)
        with self.assertRaises(ValueError):
            wire.unpack_request(inline,"/sample_chunk",self.resolve)
        for route in ("/probe","/sample_chunk"):
            body=dict(self.body,rtc=dict(horizon=25,delay=0,parent_chunk_id=None,prev_chunk_left_over=None))
            self.assertEqual(wire.unpack_request(wire.pack_request(body,route),route),body)

    def test_reply_is_exact_fp32_and_rejects_malformed_rows(self):
        good=wire.pack_reply(self.reply)
        self.assertEqual(wire.unpack_reply(good),self.reply)
        for actions in (self.actions[:-1],[[1]*7]*50,[[float("nan")]*6]*50, [[0.1]*6]*50):
            with self.assertRaises(ValueError):
                wire.pack_reply(dict(self.reply,actions=actions))
        with self.assertRaises(ValueError):
            wire.unpack_reply(good[:-4]+struct.pack("<f",float("inf")))

    def test_rejects_bad_sections_before_materialization(self):
        frame=wire.pack_request(self.body,"/probe")
        for data in (frame[:9],frame[:-1],frame+b"x",b"GRC2"+frame[4:],frame[:4]+b"\xff"*4+frame[8:],
                     b"x"*(wire.MAX_BYTES+1)):
            with self.assertRaises(ValueError):
                wire.unpack_request(data,"/probe")
        with self.assertRaises(ValueError):
            wire.unpack_request(wire.pack_reply(self.reply),"/probe")
        for bad in (True,-1,51):
            meta,a,b,c=wire._parts(frame,b"GRC1")
            meta["_rtc_wire"]["rows"]=bad
            with self.assertRaises(ValueError):
                wire.unpack_request(wire._frame(b"GRC1",meta,a,b,c),"/probe")

    def test_rejects_input_collisions_and_invalid_prefix(self):
        for updates in ({"_rtc_wire":{}},{"chunk_id":"not-a-uuid"},{"head_jpeg":""},
                        {"rtc":dict(self.body["rtc"],prev_chunk_left_over=[])},
                        {"rtc":dict(self.body["rtc"],parent_chunk_id=None)}):
            with self.assertRaises(ValueError):
                wire.pack_request(dict(self.body,**updates),"/probe")

if __name__=="__main__":
    unittest.main()
