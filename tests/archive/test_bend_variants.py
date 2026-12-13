# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import unittest

import numpy as np

from experiments.archive.bend_variants import HOP, index, route, weights
from experiments.archive.book_cases import audit_bank
from experiments.archive.fit_bend_variants import allocate, offers, split_profiles
from experiments.archive.warp_envelope import BINS, FILTERS, histogram, optimize, warped_filters


def sample(name="base",key=60,**kwargs):
    return dict(file=name,key=key,velocity=44,selector=1,phones=["t","a"],
                start=0,stop=HOP,frames=3*HOP,storage_bytes=1000,**kwargs)


class Variants(unittest.TestCase):
    def setUp(self):
        self.units = [sample(),sample("down",61,variant=[0,-150]),
                      sample("up",62,variant=[0,150])]

    def test_route(self):
        for msb,choice in [(64,0),(24,1),(104,2),(80,0)]:
            messages = [(0,[224,0,msb]),(50,[144,60,44]),(70,[176,2,22]),(600,[128,60,12])]
            score = dict(events=[sample()],messages=messages)
            route(score,index(self.units),3)
            self.assertEqual(score["events"][0]["file"],self.units[choice]["file"])
            self.assertEqual(messages,[(0,[224,0,msb]),(50,[144,60+choice,44]),
                                       (70,[176,2,22]),(600,[128,60+choice,12])])

    def test_busy_address(self):
        messages = [(0,[224,0,104]),(50,[144,60,44]),(60,[144,62,44]),
                    (600,[144,60,0]),(650,[144,62,0])]
        score = dict(events=[sample(),sample("other",62)],messages=messages)
        route(score,index(self.units),3)
        self.assertEqual(messages[1][1][1],60)

    def test_clock(self):
        self.units[1]["frames"] += 1
        with self.assertRaises(ValueError):
            index(self.units)

    def test_partition(self):
        curves = np.array([[200,-150,-150],[0,75,75],[-150,150,150]])
        result = split_profiles([(u,None) for u in self.units],{"base":curves})
        for slot,row in enumerate([1,0,2]):
            np.testing.assert_array_equal(result[slot],curves[[row]])
        proposals = list(offers(np.repeat(curves[:1],3,axis=0),weights(self.units[0])))
        self.assertEqual([p[1] for p in proposals],[-150])

    def test_donor_budget(self):
        donors = [dict(sample(str(i),i),phones=["s","t"],storage_bytes=1100) for i in (61,62)]
        profiles = {"base":np.repeat([[-150]*3,[150]*3],3,axis=0)}
        self.assertFalse(list(allocate([sample(),*donors],profiles,0)))
        donors[0]["storage_bytes"] = 2000
        self.assertEqual([row[0] for row in allocate([sample(),*donors],profiles,0)],[1])

    def test_excluded(self):
        for tracks in ([],[6]):
            model = dict(bend_variants=dict(tracks=tracks,enabled=False))
            with self.assertRaisesRegex(ValueError,"bend variant"):
                audit_bank(None,dict(units=[],phrase_model=model),{6})

    def test_neutral_prior(self):
        np.testing.assert_allclose(warped_filters()[12],FILTERS[:,:BINS],atol=1e-12)
        counts = histogram(np.array([[100,100]]),np.array([0.]))
        np.testing.assert_allclose(counts[0,[12,16]],[2/3,1/3])
        self.assertAlmostEqual(counts.sum(),1.)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"optional training dependency")
    def test_fit(self):
        x = np.random.default_rng(7).random((2,BINS))**4
        gains,start,end = optimize(x,np.eye(25)[[2,22]],"cpu")
        self.assertLess(end,start)
        self.assertLessEqual(abs(gains).max(),8.)
