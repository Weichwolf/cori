# SPDX-License-Identifier: GPL-3.0-only

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.archive.bank import RATE
from experiments.archive.breath import apply_control
from experiments.archive.fit_pcm import address_plan, basis, gain, inventory
from experiments.archive.fit_parallel import choices
from experiments.archive.intonation import mix_bent, phase_table
from experiments.archive.long_sustains import choose_take
from experiments.archive.finish_bank import sustain


class JointTests(unittest.TestCase):
    def test_control_curve(self):
        samples = np.arange(-1500, 1500)
        control = [(0, 15), (141, 125), (1907, 63), (2700, 80)]
        curve = gain(dict(frames=len(samples), breath=control))
        np.testing.assert_array_equal(np.rint(samples*curve), apply_control(samples, control))

    def test_frozen_trajectory(self):
        rng = np.random.default_rng(2)
        x, y = [rng.integers(-10000, 10000, size=n) for n in (305, 606)]
        score = dict(frames=1400, bend_range=3, wheel=[(23, -7980), (280, 7100)],
                     events=[dict(at=10, frames=800, file="x"),
                             dict(at=125, frames=1200, file="y", storage_rate=22050)])
        clock, index, row = address_plan(score, {"x": (0, len(x)), "y": (len(x)+7, len(y))})
        src = np.concatenate([np.pad(a, (3, 4)) for a in (x, y)])
        taps = src[index[:, None]+np.arange(8)]
        values = np.rint((taps*phase_table()[row]).sum(1)/(1 << 21))
        result = np.zeros(score["frames"])
        np.add.at(result, clock, values)
        np.testing.assert_array_equal(result, mix_bent(score, {"x": x, "y": y}.get))

    def test_band_reconstruction_and_edges(self):
        pcm = np.random.default_rng(8).integers(-6000, 6000, size=4410)
        for rate in (RATE, RATE//2):
            u = dict(start=200, stop=4000, phones=["ə", "b"], file="test", storage_rate=rate)
            b, left, right, w = basis(pcm, u, {"ə": 0, "b": 1})
            self.assertFalse(b[:9].any() or b[-9:].any())
            np.testing.assert_allclose(b[100:-100].sum(1), pcm[100:-100], atol=.003)
            np.testing.assert_allclose((left*(1-w)+right*w)[[0,-1]], [0,1])
            self.assertFalse(basis(pcm, dict(u, loop=[500, 1000]), {"ə": 0, "b": 1})[0].any())

    def test_later_repeat(self):
        x = np.rint(6400*np.sin(2*np.pi*np.arange(RATE)/210)).astype("<i2")
        u, _ = sustain(x, "a", 1, RATE//2)
        u.update(selector=42, key=8, velocity=97, file="one")
        new, _ = choose_take(u, x, RATE//2, 4000)
        self.assertGreater(new["loop"][1], u["loop"][1])
        self.assertEqual(new["key"], 8)
        self.assertIsNone(choose_take(u, x, RATE//2, 1200))

    def test_integer_settings(self):
        profiles = list(choices())
        self.assertGreater(len(profiles), 100)
        for control, power in profiles:
            self.assertTrue(all(0 <= v <= 127 for v in control))
            self.assertTrue(np.all((power >= 0) & (power <= 4)))

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for track, ident in [(6, "06-0001"), (1, "13-0012")]:
                row = dict(track=track, id=ident, role="inventory")
                (path/"inventory.json").write_text(json.dumps([row]))
                with self.assertRaises(ValueError):
                    inventory(path)

    def test_repeat_penalty_preserves_phone_sequence(self):
        from experiments.archive.speech import choose_phrase
        def region(labels, key):
            return dict(phones=list(labels), file=str(key), key=key, velocity=97, track=1,
                        pitch_start=210, pitch_end=210, start=80, stop=1080,
                        level_start=-25, level_end=-25, source_start=50, source_stop=1050)
        choices = {("s", "t"): [region("st", 51), region("st", 52)],
                   ("t", "s"): [region("ts", 53)]}
        selected = choose_phrase(list("stst"), choices, [210]*4, [1000]*4, repeat_cost=9)
        self.assertEqual([u["key"] for u, _ in selected], [51, 53, 52])
        with self.assertRaises(ValueError):
            choose_phrase(list("stst"), choices, [210]*4, [1000]*4, repeat_cost=-1)

    def test_stress_roles(self):
        from experiments.archive.stress_clock import adjust
        labels = ["k", "ə", "p", "iː", "t", "ɪ"]
        spans = [100]*6
        result = adjust(["sample"], labels, [(0, 5, "sample")], spans,
                        {("sample", 3): 1}, {"lə": -310, "p": 100, "r": -50})
        self.assertEqual(result, [100, 73, 100, 111, 100, 95])
        self.assertEqual(spans, [100]*6)


class InventoryRefinementTests(unittest.TestCase):
    def test_one_word_lookahead(self):
        from experiments.archive.comma_fit import learn
        from inference.models.reading_pause import predict

        rows = [(1, ",", ["she", "left"], word, False, gap)
                for word, gap in [("slowly", 90), ("softly", 370)] for _ in range(60)]
        model = learn(rows)
        for words in (["she", "left"], []):
            self.assertEqual(predict(model, ",", words, None, 155), 155)
        self.assertLess(predict(model, ",", ["she", "left"], "slowly", 0),
                        predict(model, ",", ["she", "left"], "softly", 0))
        self.assertEqual(predict(model, ".", ["she"], "softly", 260), 260)

    def test_periodic_shift(self):
        from experiments.archive.pulse_bank import normalize

        for rate in (RATE, RATE//2):
            x = np.arange(rate//4)
            pcm = np.rint(9000*np.sin(2*np.pi*182*x/rate)).astype("<i2")
            pcm[-1] = 1
            unit = dict(storage_rate=rate)
            result = normalize(pcm, unit, 1., 214)
            self.assertEqual(result.shape, pcm.shape)
            np.testing.assert_array_equal(result[[1,-1]], pcm[[1,-1]])
            y = result[rate//20:-rate//20]
            peak = np.argmax(abs(np.fft.rfft(y, n=rate)))
            self.assertLessEqual(abs(peak-214), 1)
            self.assertIs(normalize(pcm, dict(unit, loop=True), 1., 214), pcm)

    def test_cycle_agreement(self):
        from experiments.archive.cycle_selection import distance, profile

        t = np.arange(4410)/RATE
        def features(x):
            return tuple(np.array([value]) for value in profile(x,2205,210,-20))
        a = features(2300*np.cos(2*np.pi*210*t))
        b = features(2300*np.sin(2*np.pi*210*t))
        c = features(2300*np.sin(2*np.pi*420*t))
        self.assertLess(distance(a,b).item(),.01)
        self.assertGreater(distance(a,c).item(),4)

    def test_cycle_optimization(self):
        from experiments.archive.cycle_selection import optimize, profile

        t = np.arange(4410)/RATE
        sine = profile(800*np.sin(2*np.pi*210*t),2205,210,-20)
        other = profile(800*np.sin(2*np.pi*420*t),2205,210,-20)
        def take(i):
            return dict(track=1,source_start=i),None
        options = {"left":[take(0),take(1)], "right":[take(2)]}
        profiles = {("left",1):tuple(map(np.array,zip(other,sine))),
                    ("right",0):tuple(map(np.array,zip(sine)))}
        pairs = [("left","right",20)]
        self.assertEqual(optimize(options,profiles,pairs,.5)["left"],1)
        self.assertEqual(optimize(options,profiles,pairs,8.)["left"],0)

    def test_impulse_attribution(self):
        from experiments.archive.joint_report import boundary_flags

        events = [dict(at=RATE, frames=RATE)]
        flags = [dict(time_seconds=t, repeats_at_voice_period=repeat) for t,repeat in
                 [(1., True), (1.001, False), (1.2, False), (1.999, False), (2.1, False)]]
        self.assertEqual(boundary_flags(events, flags), [1.001,1.999])

    def test_reserved_cycle_candidates(self):
        from experiments.archive.cycle_selection import candidates

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, track in (("inventory", 6), ("inventory", 337), ("holdout", 1)):
                (root/"clips.json").write_text(json.dumps([dict(role=role,track=track)]))
                with self.assertRaisesRegex(ValueError, "inventory"):
                    candidates(root, {}, {})
