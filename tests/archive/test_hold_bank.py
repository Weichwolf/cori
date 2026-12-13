# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.build_bank import valid_cut
from experiments.archive.edge_clock import retime
from experiments.archive.hold_bank import assign, inventory
from experiments.archive.hold_motion import bridges, steps


class HoldTests(unittest.TestCase):
    def test_slot_constraints(self):
        loss = np.array([[3.,4.,1.,1.5],[5.,4.,4.,0.]])
        mask = np.array([[True,True,True,False],[True,True,False,True]])
        np.testing.assert_array_equal(assign(loss,mask),[2,3])
        mask[0,0] = False
        with self.assertRaises(ValueError):
            assign(loss,mask)

    def test_exclusion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"clips.json"
            for track in (6,13,103,203,337):
                row = dict(track=track,id="a",role="inventory")
                path.write_text(json.dumps([row]))
                with self.assertRaises(ValueError):
                    inventory(root,[row])
            path.write_text(json.dumps([dict(track=1,id="a",role="inventory")]))
            with self.assertRaises(ValueError):
                inventory(root,[dict(id="a",track=2)])

    def test_unvoiced_bridge(self):
        pitch = np.array([np.nan,101.,np.nan,330.,np.nan,np.nan,10.])
        np.testing.assert_array_equal(bridges(pitch),[229.])

    def test_stationary_hold(self):
        x = np.rint(6000*np.sin(2*np.pi*210*np.arange(RATE)/RATE)).astype("<i2")
        n,k,peak,missing = steps(x,dict(at=RATE//4,gate=4410,file="test"))
        self.assertEqual(n,k)
        self.assertEqual(missing,[])
        self.assertLess(peak["cents"],3.)

    def test_edge_timing(self):
        for rate in (RATE,RATE//2):
            x = np.rint(6000*np.sin(2*np.pi*260*np.arange(rate//5)/rate)).astype("<i2")
            x[-rate//400:] = 0
            u = dict(frames=8820, start=222,stop=8600,phones=["a","t","a"],
                     pitch_start=260,pitch_end=260,anchors=[4188],pitch_anchors=[0],
                     storage_rate=rate)
            new,y = retime(u,x,1,214)
            self.assertTrue(valid_cut(y))
            self.assertEqual(new["frames"],len(y)*RATE//rate)
            self.assertGreater(new["frames"],u["frames"])
            self.assertLess(new["pitch_end"],240)
            self.assertLess(new["start"]+new["anchors"][0],new["stop"])
            self.assertEqual(0,y[0])
            self.assertEqual(0,y[-1])
            self.assertIs(retime(dict(u,loop=[1,2]),x,1,214)[1],x)

    def test_register_shrinkage(self):
        from experiments.archive.edge_clock import registers

        row = dict(track=1,id="01-0012",holds=[["l","v","r",240,70]])
        goals = registers([row],214)
        self.assertTrue(214 < goals["l",-1] < 220)
        self.assertEqual(goals["v",0],goals["v",-1])
        self.assertNotIn(("r",-1),goals)
        with self.assertRaises(ValueError):
            registers([dict(row,track=6,id="06-0012")],214)

    def test_matched_motion(self):
        from experiments.archive.vowel_motion import movement

        t = np.arange(RATE)/RATE
        x = np.rint(5000*np.sin(2*np.pi*(190*t+50*t*t))).astype("<i2")
        self.assertIsNone(movement(x,.1,.15))
        step,reversal,net,_,_ = movement(x,.2,.3)
        self.assertGreater(net,25)
        self.assertLess(step,15)
        self.assertAlmostEqual(reversal,0.,places=4)
