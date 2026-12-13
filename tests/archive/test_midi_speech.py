# SPDX-License-Identifier: GPL-3.0-only
"""Regression checks for speech note selection, timing and shared wheel phase."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.archive.bank import CHANNEL, RATE
from experiments.archive.intonation import PHASE_ONE, increment, mix_bent, tuned_pcm
from experiments.archive.midi_speech import note_messages, performance, play_notes
from experiments.archive.sample_onsets import catalogue_key
from experiments.archive.speech import PRELUDE, to_midi

ON = 0x90 | CHANNEL
OFF = 0x80 | CHANNEL
WHEEL = 0xe0 | CHANNEL


class ConsonantSpan(unittest.TestCase):
    def test_measurement_excludes_different_pronunciations_in_every_run(self):
        from experiments.archive.measure_consonant_span import measure

        a,b = ("06-0001",0,"then"),("06-0001",1,"we")
        ref = [("ð",65),("ɛ",110),("n",70)]
        plain = [("ð",50),("ɛ",120),("n",60)]
        wet = [("ð",60),("ɛ",115),("n",70)]
        rows = measure([{a:(ref,plain),b:(ref,plain)}, {a:(ref,wet),b:(ref,wet[1:])}])
        self.assertEqual(rows,{"F":[[-15,-5]],"V":[[10,5]],"N":[[-10,0]]})
        with self.assertRaises(ValueError):
            measure([{a:(ref,plain)}, {a:(wet,wet)}])

    def test_closure_keeps_attack_and_rejects_loud_regions(self):
        from experiments.archive.consonant_span import closure

        for rate in (RATE,RATE//2):
            width = round(.010*rate)
            x = np.full(3*width,3000,dtype="<i2")
            self.assertEqual(closure(x,rate,0,len(x),width)[1],0)
            x[width:2*width] = np.linspace(-120,120,width)
            y,n = closure(x,rate,0,len(x),width)
            self.assertEqual(n,width)
            np.testing.assert_array_equal(y[:width+1],x[:width+1])
            np.testing.assert_array_equal(y[-width-1:],x[-width-1:])

    def test_noise_extension_is_repeatable_and_rejects_voicing(self):
        from experiments.archive.consonant_span import friction

        for rate in (RATE,RATE//2):
            x = np.random.default_rng(1).normal(size=1100)
            x = np.rint(500*np.diff(x)).astype("<i2")
            y,n = friction(x,rate,100,len(x)-100,180)
            self.assertEqual(n,180)
            np.testing.assert_array_equal(y,friction(x,rate,100,len(x)-100,180)[0])
            np.testing.assert_array_equal(y[:100],x[:100])
            np.testing.assert_array_equal(y[-100:],x[-100:])
            voiced = np.rint(3000*np.sin(np.arange(1000)*2*np.pi*200/rate))
            self.assertEqual(friction(voiced,rate,0,1000,180)[1],0)

    def test_sonorant_extension_keeps_pages_and_shifts_following_centres(self):
        from experiments.archive.consonant_span import extend
        from experiments.archive.bank import sample_bytes
        x = np.rint(4000*np.sin(np.arange(3980)*2*np.pi/200)).astype("<i2")
        x[0],x[-2],x[-1] = 0,100,0
        u = dict(phones=["n","a","t"],start=240,stop=3700,frames=len(x),
                 pitch_start=RATE/200,pitch_end=0,pitch_anchors=[200],
                 anchors=[1800],storage_bytes=sample_bytes(len(x)))
        v,y,label = extend(x,u)
        self.assertEqual(label,"n")
        self.assertEqual(sample_bytes(len(y)),u["storage_bytes"])
        self.assertEqual(v["anchors"][0],1800+len(y)-len(x))
        self.assertEqual(v["frames"],len(y))
        np.testing.assert_array_equal(y[:240],x[:240])
        np.testing.assert_array_equal(y[-300:],x[-300:])
        self.assertIsNone(extend(x,dict(u,loop=[250,400]))[2])


class ImpulseSources(unittest.TestCase):
    def test_position_maps_release_and_wrap_to_stored_region(self):
        from experiments.archive.trace_impulses import source_index
        clock = np.arange(2400,dtype=np.int64)*PHASE_ONE
        event = dict(at=10,loop=[370,950])
        self.assertEqual(source_index(event,clock,909),899)
        self.assertEqual(source_index(event,clock,960),370)
        self.assertEqual(source_index(event,clock,1550),380)
        self.assertEqual(source_index(dict(at=10),clock,1550),1540)

    def test_correlation_recovers_local_burst_at_both_rates(self):
        from experiments.archive.trace_impulses import inventory_match
        from scipy.signal import resample_poly
        raw = np.random.default_rng(3).normal(size=8000)*500
        for rate in (RATE,RATE//2):
            step = RATE//rate
            stored = raw if step==1 else resample_poly(raw,1,step)
            unit = dict(storage_rate=rate,start=100,stop=7600,
                        source_start=100,source_stop=7600)
            score,t = inventory_match(stored*.7,unit,4000//step,raw)
            self.assertLessEqual(abs(t-4000),1)
            self.assertGreater(score,.9)

    def test_contrast_search_reaches_target_and_leaves_quiet_peaks_alone(self):
        from experiments.archive.source_bursts import contrast, match_weight
        from scipy.ndimage import gaussian_filter1d
        x = np.random.default_rng(55).normal(size=1000)*20
        x[500] = 4000
        high = x-gaussian_filter1d(x,RATE*.00004)
        target = contrast(x,500,RATE)-3
        self.assertEqual(match_weight(x,high,500,RATE,target+4),0)
        weight = match_weight(x,high,500,RATE,target)
        delta = high*np.exp(-.5*((np.arange(len(x))-500)/(.00026*RATE))**2)
        self.assertAlmostEqual(contrast(x-weight*delta,500,RATE),target,delta=.1)

    def test_softening_requires_contrast_excess_in_the_sample(self):
        from experiments.archive.source_bursts import candidates, prepare
        from unittest.mock import patch
        pcm = np.random.default_rng(47).integers(-30,31,3000,dtype=np.int16)
        pcm[:2] = [0,10]
        pcm[-2:] = [10,0]
        pcm[1500] = 3000
        self.assertIn(1500,candidates(pcm,RATE))
        unit = dict(track=1)
        with patch('experiments.archive.source_bursts.inventory_match',return_value=(.96,1500)):
            original = pcm.copy()
            self.assertIs(prepare(pcm,unit,None,{1:original}),pcm)
            original[1500] = 800
            result = prepare(pcm,unit,None,{1:original})
            self.assertLess(result[1500],pcm[1500])
            np.testing.assert_array_equal(result[:1000],pcm[:1000])
            np.testing.assert_array_equal(result[-1000:],pcm[-1000:])
        with self.assertRaises(ValueError):
            prepare(pcm,dict(track=13),None,{})


class SignedVowelPitch(unittest.TestCase):
    def test_vowel_features_include_both_neighbouring_registers(self):
        from experiments.archive.vowel_direction import features
        rows = features([(1,1,"a"),(2,2,"b"),(3,3,"c")],
                        ["#","a","i","ə","#"],[4410]*5,[185,220,200],{})
        self.assertEqual([k for k,_ in rows],[1,2,3])
        self.assertGreater(rows[1][1][2],0)
        self.assertLess(rows[1][1][3],0)
        self.assertEqual(rows[0][1][2],0)
        self.assertEqual(rows[2][1][3],0)

    def test_rise_fit_can_only_change_the_step(self):
        from experiments.archive.vowel_direction import estimate
        model = dict(weights=[[-200,60]],rising=[160])
        result = estimate(np.array([[1.],[-1.]]),model)
        np.testing.assert_allclose(result,[[40,15],[50,-15]])

    def test_direction_knots_keep_the_word_centre(self):
        from experiments.archive.vowel_direction import adjust
        shape = [15,10,-30]
        self.assertEqual(adjust(shape,(120,30),0),shape)
        a,b,c = adjust(shape,(108,0),1)
        self.assertEqual(b,10)
        self.assertAlmostEqual(c-a,140)
        self.assertAlmostEqual((a+c)/2,b)

    def test_steering_rejects_breaks_and_does_not_move_register(self):
        from experiments.archive.vowel_direction import steer
        events = [dict(at=1000,direction_targets=[[500,2500,120]])]
        pitch = np.zeros(60)
        arc = steer(events,pitch,100)
        self.assertGreater(arc[35],0)
        self.assertLess(arc[15],0)
        self.assertAlmostEqual(arc.sum(),0)
        pitch[20] = np.nan
        np.testing.assert_allclose(steer(events,pitch,100),0)

    def test_reserved_track_must_never_enter_slope_training(self):
        from experiments.archive.vowel_direction import train
        with TemporaryDirectory() as temp:
            path = Path(temp)/"data.npz"
            np.savez(path,track=[1,13],x=[[1],[1]],y=[[1,2],[2,3]])
            with self.assertRaisesRegex(ValueError,"Reserved"):
                train(path,Path(temp)/"model.json")


class ExtendedOverlap(unittest.TestCase):
    def test_period_fold_preserves_a_periodic_signal(self):
        from experiments.archive.long_overlap import repeat_cycle

        lag = 200
        x = np.sin(2*np.pi*np.arange(1400)/lag)
        t = np.arange(-400,800)
        np.testing.assert_allclose(repeat_cycle(x,231,lag,t), x[t%lag], atol=1e-13)

    def test_both_directions_reuse_pages_and_preserve_centre_span(self):
        from experiments.archive.bank import sample_bytes
        from experiments.archive.build_bank import crossfade, valid_cut
        from experiments.archive.long_overlap import expand

        for rate in (RATE, RATE//2):
            n = rate//10+100
            lag = round(rate/210)
            anchor = round(.005*rate)
            t = np.arange(n)-anchor
            signal = 7000*np.sin(2*np.pi*t/lag+1)*crossfade(t,anchor)
            source = np.rint(signal).astype("<i2")
            source[-2:] = [3,0]
            step = RATE//rate
            for reverse in (False, True):
                pcm = source[::-1] if reverse else source
                start = 110 if reverse else anchor
                stop = n-1-anchor if reverse else n-111
                unit = dict(storage_rate=rate,frames=n*step,storage_bytes=sample_bytes(n),
                            start=start*step,stop=stop*step,phones=["k","i"] if reverse else ["i","k"],
                            pitch_start=0 if reverse else 210,pitch_end=210 if reverse else 0)
                extended = expand(pcm,unit,10)
                self.assertGreater(len(extended),n)
                self.assertEqual(sample_bytes(len(extended)),sample_bytes(n))
                self.assertEqual(unit["stop"]-unit["start"],(stop-start)*step)
                self.assertEqual(unit["frames"],len(extended)*step)
                self.assertEqual(unit["start"],(start+(0 if reverse else len(extended)-n))*step)
                self.assertTrue(valid_cut(extended))
                self.assertEqual(extended[0],0)
                self.assertEqual(extended[-1],0)
                stable = extended[:n//2] if reverse else extended[-(n//2):]
                np.testing.assert_array_equal(stable, pcm[:n//2] if reverse else pcm[-(n//2):])

    def test_silence_and_short_edges_are_not_extrapolated(self):
        from experiments.archive.long_overlap import extend_edge

        quiet = np.zeros(3000,dtype="<i2")
        self.assertIs(extend_edge(quiet,100,RATE,210,150),quiet)
        self.assertIs(extend_edge(quiet,100,RATE,210,10),quiet)


class WaveformAlignment(unittest.TestCase):
    def test_continuous_offset_recovers_both_directions(self):
        from experiments.archive.take_alignment import track_delay

        source = np.random.default_rng(32).normal(size=2400)*1000
        for delay in (-31,0,18):
            _,lag,_,score = track_delay(source,np.roll(source,delay),11025)
            np.testing.assert_allclose(lag,-delay,atol=.05)
            self.assertGreater(np.median(score),.99)
        self.assertIsNone(track_delay(source[:20],source[:20],11025))

    def test_alignment_keeps_untrusted_windows_and_edges(self):
        from experiments.archive.take_blend import blend

        pcm = np.rint(1500*np.sin(np.arange(4400)*.03)).astype("<i2")
        pcm[-10:] = 0
        pcm[-11] = 1
        unit = dict(start=200,stop=4100)
        t = np.arange(0,4400,100)
        data = (pcm.astype(float)*1.5, t, None, np.zeros(len(t)), None)
        self.assertIs(blend(pcm,unit,data,.5),pcm)
        data[3][:] = .99
        out = blend(pcm,unit,data,.5)
        self.assertFalse(np.array_equal(out,pcm))
        np.testing.assert_array_equal(out[:400],pcm[:400])
        np.testing.assert_array_equal(out[-500:],pcm[-500:])

    def test_recorded_bridge_rotates_to_existing_pulses(self):
        from experiments.archive.vowel_bridge import fit

        phase = np.arange(600)*1.2
        pulse = np.sin(2*np.pi*np.arange(256)/256)*np.sqrt(2)
        signal = 3000*np.interp(phase+83,np.arange(256),pulse,period=256)
        active = (phase>=64)&(phase<576)
        restored = fit(pulse,phase,signal,active)
        self.assertGreater(np.corrcoef(restored,signal)[0,1],.999)
        self.assertIsNone(fit(pulse,phase,signal*.01,active))

    def test_bridge_preserves_cut_boundaries_and_loop_samples(self):
        from experiments.archive.vowel_bridge import bridge

        phase = 2*np.pi*np.arange(RATE//10)*220/RATE
        pcm = np.rint(4000*np.sin(phase)+1100*np.sin(2*phase)).astype("<i2")
        pcm[-10:] = 0
        pcm[-11] = 1
        unit = dict(phones=["a","a"],start=260,stop=len(pcm)-260,pitch_start=220,pitch_end=220)
        waves = {"a": np.sin(2*np.pi*np.arange(256)/256)*np.sqrt(2)}
        result = bridge(pcm,unit,waves,.6)
        self.assertFalse(np.array_equal(pcm,result))
        np.testing.assert_array_equal(pcm[:6],result[:6])
        np.testing.assert_array_equal(pcm[-14:],result[-14:])
        np.testing.assert_array_equal(pcm[1500:2700],result[1500:2700])
        self.assertIs(bridge(pcm,dict(unit,loop=[400,1100]),waves,.6),pcm)

    def test_periodic_overlap_has_lower_residual(self):
        from experiments.archive.join_phase import cycle_loss
        from experiments.archive.cycle_residual import residual

        lag = 48
        x = 1000*np.sin(2*np.pi*np.arange(6*lag)/lag)
        y = x.copy()
        y[len(y)//2:] *= -1
        costs = cycle_loss(np.stack([x,y,x*.5,x*0]),lag)
        self.assertTrue(np.isfinite(costs).all())
        self.assertLess(costs[0],costs[1])
        self.assertAlmostEqual(costs[0],costs[2],places=3)
        repeated = np.tile(x,10)
        changed = repeated.copy()
        changed[len(changed)//2:] *= -1
        result,_ = residual(np.stack([repeated,changed]),len(changed)//2,lag)
        self.assertLess(result[0],result[1])


class LowBandSplices(unittest.TestCase):
    def test_pairing_excludes_both_sides_of_replacement(self):
        from experiments.archive.compare_phase import unchanged_pairs
        rows = {("a", i, "i"): i for i in range(1, 5)}
        runs = [({"a": list(text)}, rows) for text in ("abcde", "abxde")]
        for _, kept in unchanged_pairs(runs):
            self.assertEqual(list(kept.values()), [1,4])
        with self.assertRaises(ValueError):
            unchanged_pairs(runs+[({"a": list("abc")}, rows)])

    def test_steps_ignore_constant_gain_and_silence(self):
        from experiments.archive.join_phase import low_band_motion
        strengths = np.full((4,5,8), 3000.)
        strengths[1,2,0] *= 3
        strengths[2] = .4*strengths[1]
        strengths[3] = 0
        scores = low_band_motion(strengths, 50)
        self.assertEqual(scores[0], 0)
        self.assertGreater(scores[1], 0)
        self.assertAlmostEqual(scores[1], scores[2])
        self.assertEqual(scores[3], 0)

    def test_matching_preserves_crossings_loops_and_middle(self):
        from experiments.archive.anchor_power import match, edges
        for rate in (RATE, RATE//2):
            unit = dict(storage_rate=rate, start=420, stop=2*RATE//10-420,
                        phones=["a","a"], pitch_start=200, pitch_end=200)
            samples = np.rint(7000*np.sin(400*np.pi*np.arange(rate//5)/rate)).astype("<i2")
            samples[-8:] = 0
            samples[-9] = 1
            label,_,power = next(edges(samples, unit))
            target = {label: power-4}
            changed = match(samples, unit, target, .75)
            tilted = match(samples, unit, target, .75, 1.5)
            self.assertLess(next(edges(tilted, unit))[2][0], next(edges(changed, unit))[2][0])
            self.assertLess(next(edges(changed, unit))[2][0], power[0])
            np.testing.assert_array_equal(changed[:5], samples[:5])
            np.testing.assert_array_equal(changed[-12:], samples[-12:])
            np.testing.assert_array_equal(changed[rate//15:rate//8], samples[rate//15:rate//8])
            self.assertIs(match(samples, dict(unit,loop=[500,1000]), target, .75), samples)

    def test_measured_peak_stays_in_first_band(self):
        from experiments.archive.join_bands import levels
        signal = 3000*np.sin(2*np.pi*220*np.arange(RATE)/RATE)
        result = levels(signal, RATE//2)
        np.testing.assert_array_equal(result.argmax(axis=1), np.zeros(5))


class VerbForms(unittest.TestCase):
    def test_infinitives_and_participles(self):
        from experiments.archive.verb_forms import verb_form
        for text in ("did not read", "can i still read", "they ought to read",
                     "we will never read", "we can't read", "used to read"):
            self.assertEqual(verb_form(text.split(), len(text.split())-1), ["ɹ", "iː", "d"])
        for text in ("he has read", "she had already read", "it was read"):
            self.assertEqual(verb_form(text.split(), len(text.split())-1), ["ɹ", "ɛ", "d"])

    def test_homograph_without_context_uses_catalogue(self):
        from experiments.archive.verb_forms import verb_form
        self.assertIsNone(verb_form(["the", "wind"], 1))
        self.assertIsNone(verb_form(["i", "read"], 1))
        self.assertIsNone(verb_form(["read"], 0))
        self.assertEqual(verb_form(["to", "wind"], 1), ["w", "aj", "n", "d"])
        self.assertEqual(verb_form(["to", "use"], 1), ["j", "ʉː", "z"])


class SerialTiming(unittest.TestCase):
    def test_burst_before_attack_and_after_note(self):
        from experiments.archive.midi_speech import DIN_FRAMES, din_schedule
        events = [(200, bytes(data)) for data in (
            (OFF, 58, 0), (WHEEL, 0, 64), (ON, 58, 100), (0xb0 | CHANNEL, 2, 64))]
        result = din_schedule(events)
        self.assertEqual([t for t, _ in result], [200+i*DIN_FRAMES for i in range(-2, 2)])
        self.assertEqual([m for _, m in result], [m for _, m in events])

    def test_compiled_schedule_survives_json_and_midi(self):
        import json
        from unittest.mock import Mock, patch
        from experiments.archive.midi_speech import DIN_FRAMES, read_tracks
        from experiments.archive.speech import compile_voice

        voice = Mock(expression=None, bank={"phrase_model": {"din_schedule": True}})
        voice.plan.return_value = dict(frames=1000, messages=[
            (200, [WHEEL, 0, 64]), (200, [ON, 50, 100]), (800, [OFF, 50, 0])])
        with patch('experiments.archive.speech.align_joins'), TemporaryDirectory() as directory:
            score = json.loads(json.dumps(compile_voice("hello", voice, Path(directory))))
            path = Path(directory)/'experiments.archive.speech.mid'
            to_midi(score, path)
            _, events = read_tracks(path, allow_pitch_wheel=True)
            self.assertEqual(events[1][0]-events[0][0], DIN_FRAMES)
            self.assertEqual(events[1][0], round(PRELUDE*RATE)+200)

    def test_dense_start_and_later_recovery(self):
        from experiments.archive.midi_speech import DIN_FRAMES, din_schedule
        on = bytes((ON, 50, 100))
        events = [(0, on), (1, on), (500, on)]
        self.assertEqual(din_schedule(events), [(0, on), (DIN_FRAMES, on), (500, on)])

    def test_adjacent_control_reconstructs_source_before_interpolation(self):
        from experiments.archive.playback_control import pieces
        pcm = np.rint(9000*np.sin(np.arange(RATE)*2*np.pi*217/RATE)).astype(np.int16)
        parts = list(pieces(pcm, [(i/10, (i+1)/10, "a") for i in range(10)]))
        self.assertEqual(len(parts), 11)
        summed = np.zeros(len(pcm), dtype=np.int32)
        for index, (start, samples) in enumerate(parts):
            summed[start:start+len(samples)] += samples
            if index:
                self.assertEqual(samples[0], 0)
                self.assertGreater(samples[1], 0)
            if index+1 < len(parts):
                self.assertGreater(samples[-1], 0)
        np.testing.assert_array_equal(summed, pcm)


class RecordedMotion(unittest.TestCase):
    def test_original_clock_maps_the_two_anchors(self):
        from experiments.archive.take_motion import positions

        unit = dict(start=200,stop=4200,source_start=12345,source_stop=16545)
        np.testing.assert_array_equal(positions(unit,np.array([200,2200,4200])),
                                      [12345,14445,16545])

    def test_temporal_correction_retains_cut_edges_at_both_rates(self):
        from experiments.archive.restore_motion import restore

        t = np.arange(8820)/RATE
        wave = 6000*np.sin(2*np.pi*214*t)+1200*np.sin(2*np.pi*856*t)
        burst = np.exp(-.5*((t-.10)/.009)**2)
        raw = wave*(1+burst)+2500*burst*np.sin(2*np.pi*1712*t)
        for stride in (1,2):
            pcm = np.rint(wave[::stride]).astype("<i2")
            pcm[0],pcm[1],pcm[-2],pcm[-1] = 0,1,1,0
            unit = dict(storage_rate=RATE//stride,track=1,start=440,stop=8380,
                        source_start=440,source_stop=8380)
            for gain in (False,True):
                out = restore(pcm,unit,raw,.85,gain)
                self.assertEqual(out.dtype,pcm.dtype)
                self.assertEqual(len(out),len(pcm))
                self.assertFalse(np.array_equal(out,pcm))
                np.testing.assert_array_equal(out[:440//stride],pcm[:440//stride])
                np.testing.assert_array_equal(out[-440//stride:],pcm[-440//stride:])
            np.testing.assert_array_equal(restore(pcm,dict(unit,loop=[1,2]),raw,1.),pcm)
            with self.assertRaises(ValueError):
                restore(pcm,dict(unit,track=13),raw,1.)


class RecurrentProsody(unittest.TestCase):
    def setUp(self):
        from experiments.archive.clause_net import FEATURES, SHAPES

        rng = np.random.default_rng(351)
        self.x = rng.normal(size=(5,2,FEATURES))
        self.mask = np.arange(5)[:,None] < [3,5]
        self.params = [rng.normal(scale=.15,size=s) for s in SHAPES]

    def test_padded_batch_matches_independent_phrase_and_uses_both_directions(self):
        from experiments.archive.clause_net import forward, HIDDEN

        _,states = forward(self.x,self.mask,self.params)
        _,single = forward(self.x[:3,:1],self.mask[:3,:1],self.params)
        np.testing.assert_allclose(states[:3,:1],single,atol=1e-12)
        self.assertFalse(states[3:,0].any())
        _,truncated = forward(self.x[:2,:1],self.mask[:2,:1],self.params)
        np.testing.assert_allclose(single[:2,:,:HIDDEN],truncated[:,:,:HIDDEN])
        self.assertGreater(np.linalg.norm(single[0,:,HIDDEN:]-truncated[0,:,HIDDEN:]),.01)

    def test_recurrent_gradients_match_finite_differences(self):
        from experiments.archive.clause_net import forward, gradients

        y,h = forward(self.x,self.mask,self.params)
        grad = gradients(self.x,self.mask,self.params,h,y*self.mask[:,:,None])
        def objective():
            z,_ = forward(self.x,self.mask,self.params)
            return .5*np.sum(z[self.mask]**2)
        for param,g in zip(self.params,grad,strict=True):
            index = np.unravel_index(np.argmax(abs(g)),g.shape)
            value = param[index]
            param[index] = value+1e-6
            upper = objective()
            param[index] = value-1e-6
            lower = objective()
            param[index] = value
            self.assertAlmostEqual(g[index],(upper-lower)/2e-6,places=6)

    def test_range_compensation_limits_motion_and_preserves_register(self):
        from experiments.archive.clause_net import preserve_range

        hz = np.array([210.,230.,220.,190.])
        cents = 1200*np.log2(hz)
        movement = cents-cents.mean()
        change = preserve_range(hz,80.-.2*movement+[10,-20,30,-20])
        self.assertAlmostEqual(change.mean(),0.)
        self.assertAlmostEqual(np.linalg.norm(movement+change),np.linalg.norm(movement))
        delta = preserve_range(hz,np.array([-150.,180.,180.,180.]))
        self.assertLessEqual(abs(delta).max(),180.000001)
        np.testing.assert_array_equal(preserve_range(hz[:1],np.array([150.])),[0.])

    def test_quantized_pitch_only_mode_preserves_durations(self):
        from experiments.archive.clause_net import adjust, unpack
        from experiments.archive.phrase_net import pack

        layers = pack(self.params)
        params = unpack(layers)
        times = [3000,4000,5000,3000]
        model = dict(duration=0.,pitch=1.)
        durations,targets = adjust(params,model,["day"],".",["#","d","eɪ","#"],
                                   [(1,2,"day")],times,[("day",200.)])
        self.assertEqual(durations,times)
        self.assertLessEqual(abs(1200*np.log2(targets[0][1]/200)),180.001)
        layers[0][1] = float("nan")
        with self.assertRaises(ValueError):
            unpack(layers)


class BoundaryAudit(unittest.TestCase):
    def test_detects_delay_with_gain_and_inaccurate_word_alignment(self):
        from experiments.archive.audit_word_boundaries import displacement

        x = np.random.default_rng(19).normal(0, .05, RATE)
        y = np.pad(.4*x, (4321, 0))
        match = displacement(x, y, RATE//2, RATE//2+9000)
        self.assertEqual(match[0], 4321)
        self.assertAlmostEqual(match[1], 1.)

    def test_rejects_silence_and_repeated_waveforms(self):
        from experiments.archive.audit_word_boundaries import displacement

        for audio in (np.zeros(RATE), np.sin(2*np.pi*np.arange(RATE)/210)):
            self.assertIsNone(displacement(audio, audio, RATE//2, RATE//2))

    def test_harmonic_distribution_is_gain_invariant(self):
        from experiments.archive.join_phase import harmonic_motion

        lag = 48
        t = np.arange(6*lag)/lag
        base = 3500*np.sin(2*np.pi*t)
        overtone = 2000*np.sin(6*np.pi*t)
        steady = base+overtone
        changed = base+overtone*(t<3)
        signals = np.stack([steady, changed, changed*.3, np.zeros_like(t)])
        penalty = harmonic_motion(signals,lag,4)-harmonic_motion(signals,lag)
        self.assertLess(penalty[0], penalty[1])
        self.assertAlmostEqual(penalty[1], penalty[2])
        self.assertEqual(penalty[3], 0)
        with self.assertRaises(ValueError):
            harmonic_motion(signals,lag,-1)


class CompleteWordTakes(unittest.TestCase):
    def test_alignment_respects_word_edges_and_excludes_internal_silence(self):
        from experiments.archive.word_takes import aligned

        words = [(0, .3, "yes"), (.3, .6, "old")]
        phones = [(0, .1, "j"), (.1, .2, "ɛ"), (.2, .3, "s"),
                  (.3, .4, "əw"), (.4, .5, "sil"), (.5, .6, "d")]
        rows = list(aligned(words, phones))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:2], ("yes", ("j", "ɛ", "s")))
        np.testing.assert_allclose(rows[0][2:], [.05, .25, .3])

    def test_extra_duration_is_measured_between_phone_centres(self):
        from experiments.archive.word_takes import report

        labels = ("j", "ɛ", "s")
        unit = dict(phones=labels, file="sample", start=120, stop=8940)
        rows = [("yes", labels, 1, 0, 11024, 400), ("yes", labels, 2, 0, 11025, 300)]
        options = list(report(rows, [unit]))
        self.assertEqual(options, [("sample", labels, 200, [("yes", 2, 0, 11025, 300)])])


class PairedVowels(unittest.TestCase):
    def test_three_part_path_requires_voicing_room_and_matching_boundaries(self):
        from experiments.archive.expressive_midi import Expression

        expr = Expression.__new__(Expression)
        labels = ("j", "i", "ə", "z")
        expr.model = {"pair_join_limit": 10}
        expr.gap = lambda a, b: 1
        expr.nuclei = {"i": [object()]}
        parts = [dict(phones=labels[j:j+2], start=100, stop=3100, key=j,
                      pitch_start=210, pitch_end=210, band_start=[], band_end=[],
                      level_start=-15, level_end=-15) for j in range(3)]
        expr.transitions = {u["phones"]: [u] for u in parts}
        self.assertEqual(expr.split_pair(labels, 15000, 1, (), None, None), tuple(parts))
        self.assertIsNone(expr.split_pair(labels, 9500, 1, (), None, None))
        self.assertIsNone(expr.split_pair(labels, 15000, 1, (2,), None, None))
        parts[1]["key"] = 0
        self.assertIsNone(expr.split_pair(labels, 15000, 1, (), None, None))
        parts[1]["key"] = 1
        parts[0]["pitch_end"] = 0
        self.assertIsNone(expr.split_pair(labels, 15000, 1, (), None, None))


class PhraseEmphasis(unittest.TestCase):
    def test_context_changes_a_single_word_without_moving_silence(self):
        from experiments.archive.phrase_emphasis import adjust, correction

        words = ["the", "day"]
        ranges = [(1, 1, "the"), (2, 3, "day")]
        labels = ["#", "ə", "d", "eɪ", "#"]
        lengths = [1000, 4000, 4410, 4410, 1000]
        actual = adjust({"Dthe day": 20}, words, labels, ranges, lengths)
        self.assertEqual(actual, [1000, 4000, 4851, 4851, 1000])
        self.assertEqual(correction({"Dthe day": 20}, ["one", "day"], 1,
                                    labels[2:4], lengths[2:4]), 0)
        self.assertEqual(lengths[2], 4410)

    def test_relative_limits_and_extension_only_mode(self):
        from experiments.archive.phrase_emphasis import adjust

        args = (["day"], ["d", "eɪ"], [(0, 1, "day")], [1000, 1000])
        self.assertEqual(adjust({"D^ day": -90}, *args), [750, 750])
        self.assertEqual(adjust({"D^ day": -90, "extension_gain": 2}, *args), args[-1])
        self.assertEqual(adjust({"D^ day": 90, "extension_gain": 2}, *args), [1350, 1350])
        with self.assertRaises(ValueError):
            adjust({"extension_gain": -1}, *args)

    def test_fit_ignores_reserved_tracks_and_rare_phrases(self):
        from experiments.archive.phrase_emphasis import fit, matrix

        row = (1, ["day"], 0, ["d", "eɪ"], ".", [4410, 4410], 245, 190)
        for track in (6, 13, 22):
            with self.assertRaises(ValueError):
                matrix([(track, *row[1:])])
        _, x, y, _ = matrix([row]*40)
        self.assertGreater((x@fit(x,y))[0], 30)
        self.assertEqual(fit(x[:39],y[:39]).sum(), 0)


class ImpulseLocations(unittest.TestCase):
    def test_periodic_flags_and_absent_joins(self):
        from experiments.archive.measure_impulse_locations import distances

        unit = dict(start=0, stop=200, phones=["a", "i"])
        score = dict(events=[dict(file="sample", at=441, frames=200)])
        flags = [dict(time_seconds=.012, repeats_at_voice_period=repeat) for repeat in (True, False)]
        rows = list(distances(score, {"sample":unit}, flags))
        self.assertEqual(len(rows), 1)
        self.assertTrue(np.isinf(rows[0][0]))
        self.assertAlmostEqual(rows[0][1], 2.)


class FocusDuration(unittest.TestCase):
    def test_inventory_median_and_excluded_tracks(self):
        from experiments.archive.focus_duration import fit

        row = (1, ["the", "day", "of"], 1, ["d", "eɪ"], ".", [100, 200], 270, 298)
        self.assertEqual(fit([row]*99), {})
        self.assertEqual(fit([row]*100), {"101": 0})
        self.assertEqual(fit([row]*100, True), {"101": -28})
        for track in (6, 13, 22):
            with self.assertRaises(ValueError):
                fit([(track, *row[1:])])

    def test_only_primary_vowel_receives_a_context_allowance(self):
        from experiments.archive.focus_duration import focus_lengths

        phones = ["#", "a", "h", "a", "p", "i", "#"]
        lengths = [4410]*len(phones)
        ranges = [(1, 1, "a"), (2, 5, "happy")]
        stress = {("happy", 2): 0}
        actual = focus_lengths(phones, lengths, ranges, stress, {"211": 40, "100": 20})
        self.assertEqual(actual, [4410]*3+[6174]+[4410]*3)
        self.assertEqual(focus_lengths(phones, lengths, ranges, {}, {"211": 40}), lengths)
        self.assertEqual(lengths, [4410]*7)

    def test_shortening_limits_and_unknown_context(self):
        from experiments.archive.focus_duration import focus_lengths

        args = (["#", "a", "#"], [100, 900, 100], [(1, 1, "eye")], {})
        self.assertEqual(focus_lengths(*args, {"111": -28}), [100, 600, 100])
        self.assertEqual(focus_lengths(*args, {"110": 30}), args[1])
        with self.assertRaises(ValueError):
            focus_lengths(*args, {"111": 61})


class ClauseRegisterCorrection(unittest.TestCase):
    def test_stream_retains_clause_pitch_context(self):
        from experiments.archive.phrase_pitch import predict
        model = {"start!0":75,"start!1":-13,"prev!":3}
        fragment = list(predict("My dear friend,",model,previous_mark="!"))
        complete = list(predict("Look! My dear friend,",model))
        self.assertEqual(fragment,complete[1:])
        self.assertNotEqual(fragment,list(predict("My dear friend,",model)))

    def test_small_changes_leave_targets_untouched(self):
        from experiments.archive.phrase_register import adjust, features
        words = ["now"]
        targets = [("now",214)]
        size = len(next(features(".",words,".")))*3
        model = dict(weights=[49]+[0]*(size-1),minimum_cents=50)
        self.assertEqual(adjust(model,".",words,".",targets),targets)
        model["weights"][0] = -50
        self.assertLess(adjust(model,".",words,".",targets)[0][1],214)

    def test_projection_removes_linear_register_compression(self):
        from experiments.archive.phrase_register import pitch_projection
        base = np.arange(-300,301,20)
        delta = np.sin(base/50)*25-base*.08
        slope,offset = pitch_projection(base,delta)
        residual = delta-(slope*base+offset)
        self.assertAlmostEqual(residual.mean(),0)
        self.assertAlmostEqual(base@residual,0)
        with self.assertRaises(ValueError):
            pitch_projection(np.ones(3),np.arange(3))

    def test_adjust_uses_the_training_design_and_bounds_large_shifts(self):
        from experiments.archive.phrase_register import adjust, design
        words = ["how","did","you","know","that"]
        rows = [(1,"!",words,"?",[20,10,5,5,-30])]
        tracks,x,y = design(rows)
        np.testing.assert_array_equal(tracks,[1]*5)
        np.testing.assert_array_equal(y,[15,5,0,0,-35])
        weights = np.arange(x.shape[1])%9-4
        targets = [(w,200) for w in words]
        for scale in (1,100):
            model = {"weights":(weights*scale).tolist()}
            hz = np.array([v for _,v in adjust(model,"!",words,"?",targets)])
            np.testing.assert_allclose(1200*np.log2(hz/200),np.clip(x@(weights*scale),-150,150),atol=1e-8)
        with self.assertRaises(ValueError):
            adjust(model,"!",words,"?",targets[::-1])

    def test_inventory_excludes_reserved_register_tracks(self):
        from experiments.archive.book_cases import audit_bank
        for tracks in ([],[1,13]):
            data = dict(units=[],phrase_model={"phrase_register":{"tracks":tracks}})
            with self.assertRaisesRegex(ValueError,"phrase register"):
                audit_bank(Path("."),data,{13})


class FilterTransfer(unittest.TestCase):
    def test_parallel_balance_waits_for_free_slots_and_keeps_final_reset(self):
        from experiments.archive.midi_speech import DIN_FRAMES, din_schedule, schedule_balance

        cc = 0xb0 | CHANNEL
        fixed = [(0, [WHEEL,0,64]), (10, [cc,2,80]), (20, [ON,48,96]), (400, [OFF,48,0])]
        edits = [(5,[cc,53,8]), (25,[cc,53,16]), (395,[cc,53,0])]
        events = schedule_balance(sorted(fixed + edits))
        self.assertEqual([(t,m) for t,m in events if m[1]!=53], din_schedule(fixed))
        self.assertEqual([m[2] for t,m in events if m[1]==53], [16,0])
        self.assertEqual(events[-1][0],400+DIN_FRAMES)
        self.assertTrue(all(b-a>=DIN_FRAMES for (a,_),(b,_) in zip(events, events[1:])))
        self.assertEqual(schedule_balance([]), [])

    def test_filter_avoids_single_bursts_but_keeps_sustained_noise(self):
        from experiments.archive.speech_filter import transient_mask

        step = round(.010*RATE)
        grid = np.arange(9)*step
        noise = np.random.default_rng(3).normal(size=7*step)
        self.assertTrue(transient_mask(noise, grid).all())
        noise[3*step+17] = 100
        expected = np.ones(len(grid), dtype=bool)
        expected[2:5] = False
        for scale in (1, .01):
            np.testing.assert_array_equal(transient_mask(noise*scale, grid), expected)
        with self.assertRaises(ValueError):
            transient_mask(None, grid)

    def test_filter_preserves_a_final_dry_reset_after_peak_protection(self):
        from types import SimpleNamespace
        from experiments.archive.speech_filter import balance_messages

        unit = dict(start=0, stop=8820, phones=["t","k"])
        expression = SimpleNamespace(units={"pair":unit}, parallel_bp12=[116,0],
                                     model={"balance_family":"C","protect_transients":True})
        score = dict(events=[dict(file="pair", at=4410)])
        preview = np.zeros(15000)
        preview[4411] = 32767
        events = list(balance_messages(score,expression,int,32,preview))
        self.assertEqual(events[-1][1][2],0)
        self.assertTrue(any(t>10000 and m[2]==32 for t,m in events))
        self.assertFalse(any(t==4410 and m[2] for t,m in events))

    def test_filter_blend_is_local_and_resets_between_consonants(self):
        from types import SimpleNamespace
        from experiments.archive.speech_filter import balance_messages

        unit = dict(start=0, stop=8820, phones=["t","a"])
        expression = SimpleNamespace(units={"pair":unit}, model={"balance_family":"C"},
                                     parallel_bp12=[120,18])
        score = dict(events=[dict(file="pair", at=t) for t in (4410,44100)])
        events = list(balance_messages(score,expression,int,32))
        self.assertEqual([v for _,(_,_,v) in events], [8,24,32,24,8,0]*2)
        self.assertTrue(all(m[:2]==[0xb0|CHANNEL,53] for _,m in events))
        self.assertLess(events[5][0],8820)
        expression.model["balance_family"] = "F"
        self.assertFalse(list(balance_messages(score,expression,int,32)))
        expression.parallel_bp12 = None
        with self.assertRaises(ValueError):
            list(balance_messages(score,expression,int,32))

    def test_excludes_entire_passage_and_keeps_unseen_groups_dry(self):
        from experiments.archive.measure_filter_transfer import predict

        cases = np.array(["a", "a", "b", "b"])
        keys = [("i", 1), ("i", 1), ("i", 1), ("e", 1)]
        errors = np.array([[0, 10], [0, 10], [1, 0], [9, 0]])
        np.testing.assert_array_equal(predict(cases, keys, errors), [1, 1, 0, 0])

    def test_dry_path_preserves_the_reference(self):
        from experiments.archive.measure_filter_transfer import distances

        pcm = np.random.default_rng(17).integers(-8000, 8000, 4096, dtype=np.int16)
        positions = [1024, 2048]
        errors = distances(pcm, positions, pcm, positions, [(64, 18, 0), (80, 18, 32)])
        np.testing.assert_array_equal(errors[:, 0], 0)
        self.assertTrue(np.all(errors[:, 1] > 0))


class PerformedBends(unittest.TestCase):
    def test_stored_positions_follow_the_final_wheel_clock(self):
        from experiments.archive.performed_bends import clock, profile
        from experiments.archive.expressive_midi import HOP
        from experiments.archive.intonation import wheel_phase

        score = dict(wheel=[(0,3000),(750,-4000),(750,-2000),(1050,1000),(1540,0)],
                     bend_range=3,frames=4000)
        phase = wheel_phase(score)
        for start in (0,315,750,918,1540):
            expected = []
            for offset in range(0,1600,HOP):
                frame = np.searchsorted(phase,phase[start]+offset*PHASE_ONE,side="right")-1
                wheel = [w for t,w in score["wheel"] if t<=frame][-1]
                expected.append(wheel*300/8192)
            np.testing.assert_allclose(profile(clock(score),start,1600),expected)

    def test_formant_strength_depends_on_direction_and_phone(self):
        from experiments.archive.formant_bank import predict
        from experiments.archive.expressive_midi import HOP

        unit = dict(start=0,stop=4*HOP,phones=["s","a"])
        up = np.full((6,5),200.)
        np.testing.assert_allclose(predict(up,unit,"vowel"),np.linspace(0,150,5))
        np.testing.assert_allclose(predict(-up,unit,"down"),np.linspace(0,-150,5))
        np.testing.assert_allclose(predict(up,unit,"down"),0)
        np.testing.assert_allclose(predict(np.vstack((up,-up)),unit,"vowel"),0)
        np.testing.assert_allclose(predict(up,unit,"mean"),200*6/9)
        with self.assertRaises(ValueError):
            predict(up,unit,"unknown")


class Cadence(unittest.TestCase):
    def test_selection_pitch_preserves_internal_intervals_and_silence(self):
        from experiments.archive.speech import selection_pitch

        source = [0.,100.,200.,0.,180.,0.]
        ranges = [(1,3,"a"),(4,4,"b")]
        targets = [("a",220.),("b",160.)]
        result = selection_pitch(source,ranges,targets,1.)
        self.assertAlmostEqual(result[2]/result[1],2.)
        self.assertAlmostEqual((result[1]*result[2])**.5,220.)
        self.assertAlmostEqual(result[4],160.)
        self.assertEqual(result[3],0.)
        self.assertEqual(selection_pitch(source,ranges,targets,0.),source)
        with self.assertRaises(ValueError):
            selection_pitch(source,ranges,targets[::-1],1.)

    def test_phrase_contrast_keeps_time_weighted_register(self):
        from experiments.archive.cadence import contrast

        words = list("abcde")
        spans = [(i,i,w) for i,w in enumerate(words)]
        lengths = [80,170,260,100,460]
        for hz in ([260,245,222,192,179],[150,170,210,225,240]):
            original = list(zip(words,hz))
            adjusted = contrast(original,spans,lengths,.5)
            self.assertEqual([w for w,_ in adjusted],words)
            delta = 1200*np.log2(np.array([f for _,f in adjusted])/hz)
            self.assertAlmostEqual(np.average(delta,weights=lengths),0.)
            self.assertAlmostEqual(delta[0],delta[1])
            self.assertAlmostEqual(delta[-1],delta[-2])
            self.assertAlmostEqual(abs(delta[0]-delta[-1]),150.)
            self.assertGreater((delta[0]-delta[-1])*(hz[0]-hz[-1]),0)
            self.assertEqual(contrast(original[:3],spans[:3],lengths,.5),original[:3])

    def test_cadence_fit_and_training_provenance(self):
        from experiments.archive.cadence import adjust, features, fit
        from experiments.archive.book_cases import audit_bank

        rows = [(track,features(8,i,"."),-90. if i==7 else 0.)
                for track in [1,2,3] for _ in range(20) for i in range(8)]
        model = fit(rows)
        self.assertEqual(model["tracks"],[1,2,3])
        result = adjust(model,[(str(i),200) for i in range(8)],".")
        self.assertLess(result[-1][1],result[0][1])
        for tracks in ([],[1,13]):
            data = dict(units=[],phrase_model={"cadence":dict(model,tracks=tracks)})
            with self.assertRaisesRegex(ValueError,"cadence tracks"):
                audit_bank(Path("."),data,{13})

    def test_cadence_comparison_uses_shared_phrases(self):
        from experiments.archive.measure_cadence import report, spans

        self.assertEqual(list(spans("one, two three four five.",{})),
                         [(1,["two","three","four","five"],".")])
        a,b = list(report([{"a":(400,300),"b":(30,30)},{"a":(400,350)}]))
        self.assertEqual(a["count"],1)
        self.assertEqual(b["mean_abs_error"],50)
        with self.assertRaises(ValueError):
            list(report([{"a":(400,300)},{"a":(410,350)}]))


class WordClock(unittest.TestCase):
    def test_anchors_nuclei_and_fallbacks_keep_word_positions(self):
        from experiments.archive.word_clock import mark_words, intervals

        def unit(phones,**kwargs):
            return dict(phones=list(phones),start=50,stop=250,**kwargs)
        seq = [(unit("#ab",anchors=[100]),False,None),
               (unit("bb",nucleus=True),False,None),
               (unit("b#"),True,None),(unit("#c"),True,None),(unit("c#"),False,None)]
        marked = list(mark_words(seq,[(1,2,"one"),(3,3,"two")],[100]*5))
        events = [dict(u,at=200*i) for i,(u,_,_) in enumerate(marked)]
        self.assertEqual(list(intervals(events)),[(100,650,200),(650,950,100)])
        self.assertTrue(all("word_cuts" not in u for u,_,_ in seq))
        with self.assertRaises(ValueError):
            list(intervals([dict(at=0,word_cuts=[(100,10)])]))

    def test_wheel_moves_only_away_from_voicing_and_preserves_guards(self):
        from experiments.archive.word_clock import correct
        from experiments.archive.sample_onsets import guard_limits

        hop = 176
        pitch = np.full(101,np.nan)
        pitch[30:60] = 20.
        events = [dict(at=0,word_cuts=[(0,0),(hop*50,hop*40)]),
                  dict(at=hop*80,word_cuts=[(hop*20,hop*60)])]
        bends = np.zeros(len(pitch),dtype=int)
        correct(bends,pitch,events,hop,96,3,1.)
        self.assertGreater(bends[15],0)
        self.assertLess(bends[73],0)
        np.testing.assert_array_equal(bends[28:62],0)
        lo,hi = guard_limits(len(bends),hop,events,96,3)
        self.assertTrue(np.all((lo<=bends)&(bends<=hi)))
        self.assertEqual(bends[-1],0)
        with self.assertRaises(ValueError):
            correct(bends,pitch,events,hop,96,3,1.1)

    def test_pitch_power_is_independent_of_batch_size(self):
        from experiments.archive.pitch_feedback import contour

        t = np.arange(RATE//10)/RATE
        for amplitude in (100.,250.):
            pcm = amplitude*np.sin(2*np.pi*200*t)
            centre = RATE//20
            pitch,level = contour(pcm,[centre])
            repeated,levels = contour(pcm,[centre]*128)
            np.testing.assert_allclose(levels,level[0])
            np.testing.assert_allclose(repeated,pitch[0])
            half = round(.012*RATE)
            expected = 10*np.log10(1+np.var(pcm[centre-half:centre+half]))
            self.assertAlmostEqual(level[0],expected,places=9)
            self.assertEqual(np.isfinite(pitch[0]),amplitude==250.)

    def test_upper_band_energy_reuses_the_pitch_spectrum(self):
        from experiments.archive.pitch_feedback import contour

        times = np.arange(RATE//10)/RATE
        centres = np.array([RATE//20])
        for hz in (200,6000):
            pcm = 2000*np.sin(2*np.pi*hz*times)
            pitch,level,upper = contour(pcm,centres,brightness=True)
            np.testing.assert_equal((pitch,level),contour(pcm,centres))
            if hz==6000:
                self.assertAlmostEqual(upper[0],10*np.log10(2000**2/2),delta=.1)
            else:
                self.assertLess(upper[0],level[0]-20)

    def test_noise_protection_leaves_quiet_timing_and_voicing_available(self):
        from experiments.archive.word_clock import correct

        pitch = np.full(101,np.nan)
        pitch[70:] = 0.
        high = np.zeros(len(pitch))
        high[30:] = 70.
        events = [dict(at=0,word_cuts=[(0,0),(17600,13000)])]
        for centre,expected in ((False,500),(True,0)):
            bends = np.full(len(pitch),500)
            bends[-1] = 0
            correct(bends,pitch,events,176,96,3,1.,high,centre)
            self.assertGreater(bends[15],500)
            self.assertEqual(bends[50],expected)
            self.assertEqual(bends[80],500)
            self.assertEqual(bends[-1],0)
        with self.assertRaises(ValueError):
            correct(bends,pitch,events,176,96,3,1.,high[:-1])

    def test_sibilant_report_uses_shared_centres_and_upper_bands(self):
        from experiments.archive.measure_colour import report

        zero = np.zeros(15)
        shifted = zero.copy()
        shifted[8:11] = [-3,1,2]
        one = {("a",0,"s"):(zero,shifted),("a",1,"dʒ"):(zero,zero)}
        two = {("a",0,"s"):(zero,zero),("a",1,"dʒ"):(zero,zero),("a",2,"ʃ"):(zero,zero)}
        result = report([one,two],True)
        self.assertEqual(result[0]["sibilant"]["upper_abs_db"],2.)
        self.assertEqual(result[1]["sibilant"]["count"],1)
        self.assertNotIn("stop",result[0])

    def test_duration_report_observes_final_text_prediction(self):
        from experiments.archive.measure_word_pace import planned_words

        class Voice:
            def plan(self,text,*,observe_target):
                observe_target([text],0,["a"],".",[RATE//4])

        self.assertEqual(planned_words(Voice(),"one"),[("one",250.,True)])


class PlaybackColour(unittest.TestCase):
    def test_isolated_burst_preserves_storage_edges_and_loops(self):
        from experiments.archive.transient import soften

        for rate in (RATE,RATE//2):
            unit = dict(storage_rate=rate)
            signal = np.zeros(2048,dtype="<i2")
            signal[50:-50] = 100
            signal[1024] = 15000
            result = soften(signal,unit,.65)
            self.assertLess(result[1024],signal[1024])
            self.assertEqual(result.dtype,signal.dtype)
            np.testing.assert_array_equal(result[:900],signal[:900])
            np.testing.assert_array_equal(result[1150:],signal[1150:])
            for keep in (dict(loop=[500,1500]),dict(inhale=True)):
                np.testing.assert_array_equal(soften(signal,unit|keep,.65),signal)

    def test_burst_contrast_tracks_duration_and_is_gain_invariant(self):
        from experiments.archive.measure_bursts import contrast

        t = np.arange(RATE//10)/RATE
        tone = np.sin(2*np.pi*6500*t)
        burst = tone*np.exp(-((t-.05)/.0004)**2)
        marks = [(.02,.08,"t"),(.02,.08,"s")]
        peaks = contrast(burst,marks)
        self.assertIsNone(peaks[1][1])
        self.assertGreater(peaks[0][1],contrast(tone,marks)[0][1]+10)
        self.assertAlmostEqual(peaks[0][1],contrast(burst*.2,marks)[0][1])
        self.assertIsNone(contrast(tone*0,marks)[0][1])

    def test_sustained_bright_signal_is_preserved(self):
        from experiments.archive.transient import soften

        x = np.rint(5000*np.cos(np.arange(4097)*np.pi/3)).astype("<i2")
        np.testing.assert_array_equal(soften(x,{},.65),x)

    def test_calibration_selection_excludes_reserved_chapters(self):
        from experiments.archive.calibrate_voice import select

        rows = [dict(track=1,role="inventory",duration=10,text="one",id=str(i)) for i in range(6)]
        self.assertEqual([r["id"] for r in select(rows,{"one"},2)],["1","4"])
        self.assertFalse(list(select(rows,{"two"},2)))
        for forbidden in (dict(track=6),dict(track=13),dict(track=22),dict(role="evaluation")):
            with self.assertRaises(ValueError):
                list(select([dict(rows[0],**forbidden)],{"one"},1))

    def test_envelope_weights_and_storage_edges(self):
        from experiments.archive.playback_colour import adjust, envelope, EDGES
        from experiments.archive.build_bank import valid_cut

        profiles = {"V":(200,np.ones(len(EDGES))),"a":(35,np.full(len(EDGES),3.))}
        np.testing.assert_allclose(envelope("a",profiles,True)[1:11],2.)
        np.testing.assert_allclose(envelope("a",profiles,False)[1:11],1.)
        np.testing.assert_array_equal(envelope("a",profiles,True)[11:],0.)
        for rate in (RATE,RATE//2):
            n = rate//8
            t = np.arange(n)/rate
            pcm = np.rint(5000*np.sin(2*np.pi*210*t)).astype("<i2")
            pcm[:2] = pcm[-2:] = 0
            pcm[2] = pcm[-3] = 1
            unit = dict(start=150,stop=4800,storage_rate=rate,phones=["a","a"])
            out = adjust(pcm,unit,profiles,1.,True)
            self.assertEqual(len(out),len(pcm))
            self.assertTrue(valid_cut(out))
            np.testing.assert_array_equal(out[:10],pcm[:10])
            np.testing.assert_array_equal(out[-10:],pcm[-10:])
            self.assertFalse(np.array_equal(out,pcm))
            for key in ("loop","inhale"):
                np.testing.assert_array_equal(adjust(pcm,dict(unit,**{key:True}),profiles,1.,True),pcm)


class ReleaseControl(unittest.TestCase):
    def test_breath_follows_underlying_curve_and_resets_at_boundary(self):
        from experiments.archive.stop_control import WINDOW, shape

        cc = 0xb0|CHANNEL
        score = {"events":[{"file":"p","at":10}],
                 "messages":[(0,[cc,2,80]),(12,[cc,2,100]),(20,[cc,2,60]),
                             (30,[ON,72,120]),(12+WINDOW,[cc,2,75])]}
        shape(score,{"p":[WINDOW,32,4]},lambda t:t+2)
        self.assertEqual([(t,p[2]) for t,p in score["messages"] if p[:2]==[cc,2]],
                         [(0,80),(12,127),(20,95),(12+WINDOW,75)])
        self.assertEqual([(t,p[2]) for t,p in score["messages"] if p[:2]==[cc,53]],
                         [(12,32),(12+WINDOW,0)])
        self.assertIn((30,[ON,72,120]),score["messages"])

    def test_touching_gestures_restore_previous_breath(self):
        from experiments.archive.stop_control import WINDOW, shape

        cc = 0xb0|CHANNEL
        score = {"events":[{"file":"a","at":0},{"file":"b","at":WINDOW}],
                 "messages":[(0,[cc,2,90])]}
        shape(score,{"a":[WINDOW,24,1],"b":[WINDOW,40,-1]},int)
        self.assertEqual([p[2] for t,p in score["messages"] if p[1]==53],[24,40,0])
        self.assertEqual([p[2] for t,p in score["messages"] if p[1]==2],[101,80,90])


class AlignmentDictionary(unittest.TestCase):
    def test_alignment_uses_union_of_predictions_and_known_readings(self):
        from training.corpus.realign_book import extend

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder/"source.dict"
            original.write_text("royce 0.99 0.1 1 1 ɹ ɔj s")
            def generate(command,labels,model,output,*args):
                self.assertEqual(labels.read_text(),"reuss\n")
                output.write_text("reuss ɹ iː ɐ s\n")
            path = extend(original,{"reuss","royce"},folder,generate,{"reuss":"royce"})
            lines = [line.split() for line in path.read_text().splitlines()]
            self.assertEqual([l[0] for l in lines],["royce","reuss","reuss"])
            self.assertEqual(lines[-1][1:],lines[0][1:])
            self.assertEqual(original.read_text(),"royce 0.99 0.1 1 1 ɹ ɔj s")

    def test_missing_predictions_stop_measurement(self):
        from training.corpus.realign_book import extend

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder/"source.dict"
            original.write_text("one 0.99 0.1 1 1 w ʌ n\n")
            with self.assertRaisesRegex(ValueError,"two"):
                extend(original,{"two"},folder,lambda *a:a[3].touch(),{})


class DerivedPronunciations(unittest.TestCase):
    def test_inflection_depends_on_sound(self):
        from inference.frontend.word_forms import derive
        entries = {"book":("b","ʊ","k"),"bird":("b","ɜː","d"),"wish":("w","ɪ","ʃ"),
                   "busy":("b","ɪ","z","i"),"bending":("b","ɛ","n","d","ɪ","ŋ")}
        self.assertEqual(derive("books",entries.get),("b","ʊ","k","s"))
        self.assertEqual(derive("bird's",entries.get),("b","ɜː","d","z"))
        self.assertEqual(derive("wishes",entries.get),("w","ɪ","ʃ","ɪ","z"))
        self.assertEqual(derive("busily",entries.get),("b","ɪ","z","ɪ","l","i"))
        self.assertEqual(derive("unbending",entries.get),("ʌ","n",*entries["bending"]))
        self.assertIsNone(derive("unknown",entries.get))

    def test_stream_and_offline_share_entries_and_ignore_generated_stems(self):
        from types import SimpleNamespace
        from experiments.archive.speech import prepare_lexicon, add_stream_pronunciations
        from inference.frontend.lexicon import read_lexicon

        with TemporaryDirectory() as temp:
            path = Path(temp)/'speech.dict'
            path.write_text("royce ɹ ɔj s\nbird b ɜː d\n")
            rules = path.with_name("pronunciation-rules.json")
            rules.write_text('{"derive":true,"aliases":{"reuss":"royce","bird":"royce"}}')
            lex = prepare_lexicon("Reuss birds",path,None)
            self.assertEqual(lex["reuss"],("ɹ","ɔj","s"))
            self.assertEqual(lex["birds"],("b","ɜː","d","z"))
            voice = SimpleNamespace(bank={},lexicon=read_lexicon(path))
            add_stream_pronunciations(voice,"birds")
            add_stream_pronunciations(voice,"Reuss")
            self.assertEqual(voice.lexicon,lex)
            lex["zorp"] = ("z","ɒ","p")
            lex.expand(["zorps"])
            self.assertNotIn("zorps",lex)
            rules.write_text('{"aliases":{"word":"unknown"}}')
            with self.assertRaises(ValueError):
                read_lexicon(path)


class PronunciationReview(unittest.TestCase):
    def test_aspiration_uses_the_dominant_dictionary_entry(self):
        from inference.frontend.lexicon import read_lexicon

        with TemporaryDirectory() as temp:
            path = Path(temp)/'speech.dict'
            path.write_text("peace 0.99 pʰ iː s\nspecies 0.99 s pʲ iː ʃ iː z\n"
                            "to 0.16 tʰ ʉː\nto 0.99 t ə\ncare 0.99 cʰ ɛː\n")
            aspirated = set()
            lexicon = read_lexicon(path,aspirated=aspirated)
            self.assertEqual(aspirated,{"peace","care"})
            self.assertEqual(lexicon["peace"],("p","iː","s"))
            self.assertEqual(lexicon["to"],("t","ə"))
            self.assertEqual(lexicon,read_lexicon(path))

    def test_word_initial_release_preserves_other_uses(self):
        from experiments.archive.expressive_midi import Expression

        engine = Expression.__new__(Expression)
        engine.model = {}
        engine.aspirated = {"peace"}
        phones = ["#","p","iː","s","p","iː","s","#"]
        def region(a,b):
            return dict(phones=[a,b],start=0,stop=4410,pitch_start=0,pitch_end=0)
        sequence = [(region(a,b),False) for a,b in zip(phones,phones[1:])]
        special = dict(region("p","iː"),aspirated=True)
        engine.releases = {("p","iː"):special}
        result = engine.lengthen(sequence,phones,[4410]*len(phones),[(1,3,"peace"),(4,6,"other")])
        self.assertIs(result[1][0],special)
        self.assertIs(result[4][0],sequence[4][0])
        self.assertNotIn("aspirated",sequence[1][0])

    def test_stop_positions_follow_split_and_held_phones(self):
        from experiments.archive.stop_usage import positions

        def segment(a,b,split=False,hold=False):
            return dict(phones=[a,b],nucleus=hold),split
        sequence = [segment("#","a"),segment("a","a",hold=True),segment("a","#",True),
                    segment("#","p",True),segment("p","iː"),segment("iː","s"),
                    segment("s","p"),segment("p","iː")]
        self.assertEqual(list(positions(sequence,[(1,1,"a"),(2,3,"pea"),(4,6,"speak")],
                                        {"pea","speak"})),[4])

    def test_stop_activity_is_gain_invariant(self):
        from experiments.archive.measure_stops import activity

        signal = np.full(RATE,4000.)
        high = np.zeros_like(signal)
        high[round(.08*RATE):round(.1*RATE)] = 500.
        for gain in (1.,.25):
            self.assertEqual(activity(signal*gain,high*gain,.02,.1,.25),20)

    def test_keep_coda_and_require_recording(self):
        from experiments.archive.pronunciation_review import apply_vowel

        bank = dict(observed_pronunciations={"as":["ej","z"]},context_pronunciations={},
                    units=[{"phones":["a","z"]}])
        with self.assertRaisesRegex(ValueError,"transition"):
            apply_vowel(bank,"as","ə")
        self.assertEqual(bank["observed_pronunciations"]["as"],["ej","z"])
        apply_vowel(bank,"as","a")
        self.assertEqual(bank["observed_pronunciations"]["as"],["a","z"])
        for context in ("vowel","consonant","end"):
            self.assertEqual(bank["context_pronunciations"]["as"][context],["a","z"])


class BreathGroup(unittest.TestCase):
    def test_inferred_comma_keeps_paragraph_and_word_sequence(self):
        from experiments.archive.breath_group import locate
        from unittest.mock import patch
        from experiments.archive.speech import WORD
        from inference.frontend.lexicon import phrase_parts

        text = "Stay.\n\nWe left before dawn, but they came home."
        with patch('experiments.archive.breath_group.design',return_value=(None,None)), \
             patch('experiments.archive.breath_group.estimate',side_effect=[(.8,.6,2),(.9,.2,2)]):
            changed,cuts = locate(text,None,{})
        self.assertEqual(cuts,{3})
        self.assertEqual(changed,"stay.\n\nwe left, before dawn, but they came home.")
        self.assertEqual(WORD.findall(changed),WORD.findall("".join(phrase_parts(text))))

    def test_no_decision_from_location_alone(self):
        from experiments.archive.breath_group import locate, design
        tree = (("PRON",1,"nsubj"),("VERB",-1,"root"),("ADP",3,"case"),("NOUN",1,"obl"))
        parse = lambda words:tree
        x,v = design("we left before dawn".split(),parse)
        model = dict(risk=[0]*len(v),location=[0]*x.shape[1])
        self.assertEqual(locate("We left before dawn.",parse,model),("we left before dawn.",set()))

    def test_breath_group_training_provenance(self):
        from experiments.archive.book_cases import audit_bank
        for tracks in ([],[1,13]):
            with self.assertRaisesRegex(ValueError,"breath group tracks"):
                audit_bank(None,{"units":[],"phrase_model":{"breath_group":{"tracks":tracks}}},{13})


class ReadingPause(unittest.TestCase):
    def test_training_paragraphs_require_blank_line_and_exact_alignment(self):
        from inference.models.reading_pause import examples

        aligned = [(0,.1,"stay"),(.7,.8,"here")]
        for gap,paragraph in [("  ",False),("\n",False),("\n \n",True),("\r\n\r\n",True)]:
            result = list(examples("Stay."+gap+"Here.",aligned,{}))
            self.assertEqual(result,[(".",["stay"],"here",paragraph,600)])
        self.assertEqual(list(examples("Stay. Away.",aligned,{})),[])

    def test_pause_fit_falls_back_when_context_is_unavailable(self):
        from training.fit.reading_pause import fit
        from inference.models.reading_pause import predict

        rows = [(1,".",["she","spoke"],"then",False,900)]*80
        rows += [(1,".",["he","wrote"],"then",True,1400)]*30
        model = fit(rows)
        self.assertAlmostEqual(model["paragraph"],500,delta=2)
        self.assertEqual(predict(model,"?",["he"],None,700),700)
        self.assertEqual(predict({"weights":{",":[20]}},",",["test"],None,240),240)

    def test_stream_paragraphs_survive_fragmented_line_breaks(self):
        from io import BytesIO
        from experiments.archive.speech import read_blocks

        class ByteStream(BytesIO):
            def read1(self,size):
                return self.read(1)

        for reader in (BytesIO,ByteStream):
            for space,expected in [("  ",0),("\n",0),("\n\n",1),("\r\n \r\n\n",1)]:
                blocks = list(read_blocks(reader(("Stay."+space+"Go.").encode()),paragraphs=True))
                self.assertEqual(blocks.count(None),expected)
                self.assertEqual([x.strip() for x in blocks if x],["Stay.","Go."])
            stream = reader(b"Stay.\n\nGo, now.")
            self.assertEqual(list(read_blocks(stream,paragraphs=True,lookahead=True))[1],None)

    def test_punctuation_report_uses_only_internal_phrase_boundaries(self):
        from experiments.archive.measure_word_pace import punctuation_report

        texts = {"clip":"Stay here, then go. Wait!"}
        rows = [dict(case="clip",index=i,word=w,gap_difference_ms=gap)
                for i,(w,gap) in enumerate(zip("stay here then go wait".split(),["",50,-20,60,40]))]
        report = punctuation_report(texts,{},rows)
        self.assertEqual(set(report),{",",".","all"})
        self.assertEqual(report["all"],dict(count=2,bias_ms=10,mean_abs_ms=30,median_abs_ms=30))
        rows[2]["word"] = "away"
        with self.assertRaisesRegex(ValueError,"differs"):
            punctuation_report(texts,{},rows)

    def test_pause_training_provenance(self):
        from experiments.archive.book_cases import audit_bank

        for tracks in ([],[1,13]):
            model = {"reading_pause":{"tracks":tracks,"weights":{}}}
            with self.assertRaisesRegex(ValueError,"reading pause tracks"):
                audit_bank(Path("."),dict(units=[],phrase_model=model),{13})


class CommaTiming(unittest.TestCase):
    def test_join_only_learned_introductions(self):
        from experiments.archive.phrase_pitch import examples
        from inference.frontend.lexicon import phrase_parts

        text = "And, however, we met. An island, and, a boat."
        links = ["and","however"]
        self.assertEqual(phrase_parts(text).count(","),4)
        parts = phrase_parts(text,links)
        self.assertEqual(parts.count(","),1)
        self.assertEqual(parts[0].split(),["and","however","we","met"])
        self.assertEqual(phrase_parts("And,",links)[1],",")
        self.assertEqual(phrase_parts("And; we met.",links)[1],";")
        self.assertIn("length4",next(examples(text,links))[1])

    def test_stream_waits_for_attached_clause(self):
        from io import BytesIO
        from experiments.archive.speech import read_blocks

        class Fragments(BytesIO):
            def read1(self,n):
                return self.read(1)

        raw = b"And, we met. But,\nWhy, now?"
        parts = list(read_blocks(Fragments(raw),["and","but"]))
        self.assertEqual([s.strip() for s in parts],["And, we met.","But,","Why,","now?"])
        self.assertEqual("".join(parts).replace("\n",""),raw.decode().replace("\n",""))
        self.assertEqual(list(read_blocks(BytesIO(b"And,"),["and"])),["And,"])

    def test_trailing_aside_requires_two_commas(self):
        from io import BytesIO
        from inference.frontend.lexicon import phrase_parts
        from experiments.archive.speech import read_blocks
        from experiments.archive.phrase_pitch import examples

        class Fragments(BytesIO):
            def read1(self,n):
                return self.read(1)

        text = "I knew, indeed, he left. I knew, indeed he left."
        trailing = ["indeed"]
        parts = phrase_parts(text,(),trailing)
        self.assertEqual(parts.count(","),2)
        self.assertEqual(parts[0].split(),["i","knew","indeed"])
        self.assertIn("length3",next(examples(text,(),trailing))[1])
        for stream in (BytesIO,Fragments):
            blocks = read_blocks(stream(text.encode()),(),trailing)
            self.assertEqual([s.strip() for s in blocks],
                             ["I knew, indeed,","he left.","I knew,","indeed he left."])
            blocks = read_blocks(stream(b"I knew,\nindeed, he left."),(),trailing)
            self.assertEqual([s.strip() for s in blocks],["I knew,","indeed,","he left."])

    def test_comma_duration_lookahead(self):
        from io import BytesIO
        from experiments.archive.speech import read_blocks
        from experiments.archive.comma_duration import predict, examples

        class Fragments(BytesIO):
            def read1(self,n):
                return self.read(1)

        text = "I knew, indeed, he'd left. We went,\nthen returned."
        for stream in (BytesIO, Fragments):
            blocks = read_blocks(stream(text.encode()), (), ["indeed"], lookahead=True)
            self.assertEqual([(s.strip(),word) for s,word in blocks],
                             [("I knew, indeed,", "he'd"),("he'd left.",None),
                              ("We went,",None),("then returned.",None)])
        aligned = [(0,.1,"we"),(.1,.3,"went"),(.45,.6,"then")]
        self.assertEqual(list(examples("we went, then",aligned,{})),[(["we","went"],"then",150)])
        self.assertEqual(list(examples("we went, home then",aligned,{})),[])
        self.assertEqual(predict({"bias":300,"rthen":-60},["we","went"],"then"),240)

    def test_aside_training_requires_matching_neighbours(self):
        from experiments.archive.comma_timing import insertions, trailing_words

        aligned = [(0,.3,"knew"),(.33,.5,"indeed"),(.75,.9,"he")]
        self.assertEqual(list(insertions("Knew, indeed, he",aligned)),[("indeed",30,250)])
        for text in ("Think, indeed, he","Knew, indeed, she","Knew indeed, he"):
            self.assertEqual(list(insertions(text,aligned)),[])
        self.assertEqual(trailing_words({"rare":[(0,300)]*9,"and":[(310,0)]*20,
                                         "sir":[(0,300)]*6+[(250,0)]*4}),["sir"])

    def test_aside_validation_excludes_whole_track(self):
        from experiments.archive.comma_timing import insertion_report

        rows = [(1,"sir",0,300)]*10+[(2,"sir",310,0)]
        self.assertEqual(insertion_report(rows),dict(examples=11,attached=1,short_gap=0))

    def test_require_joint_duration_and_pause_evidence(self):
        from experiments.archive.comma_timing import linked_intro

        self.assertFalse(linked_intro([(160,0)]*9))
        self.assertFalse(linked_intro([(150,0)]*4+[(400,0)]*3+[(150,200)]*3))
        self.assertTrue(linked_intro([(160,0)]*6+[(400,230)]*4))

    def test_training_requires_both_words(self):
        from experiments.archive.comma_timing import examples

        aligned = [(0,.2,"and"),(.24,.5,"she"),(.5,.8,"ran")]
        self.assertEqual(list(examples("And, she ran.",aligned)),[("and",200,40)])
        self.assertEqual(list(examples("And, he ran.",aligned)),[])
        self.assertEqual(list(examples("And she, ran.",aligned)),[])


class RegisterMeasurement(unittest.TestCase):
    def test_limit_time_integrates_across_notes(self):
        from experiments.archive.measure_register import limit_time

        events = [(450,WHEEL,127,127),(510,ON,60,97),(650,WHEEL,0,64),
                  (850,WHEEL,0,0),(950,WHEEL,0,64),(1450,OFF,60,0)]
        self.assertEqual(limit_time(events,500),(.3,1.))

    def test_passage_centres_and_final_register(self):
        from experiments.archive.measure_register import summarize
        from experiments.archive.phrase_pitch import CENTER_HZ

        def sample(cents,final):
            hz = CENTER_HZ*2**(cents/1200)
            return hz,hz,hz,final

        groups = [[sample(200,False),sample(0,True)],
                  [sample(0,False),sample(-200,True)]]
        report = summarize(groups)
        self.assertEqual(report["spread_cents"]["text"],100.)
        self.assertEqual(report["median_final_cents"]["midi"],-100.)
        self.assertEqual(report["midi_recording_correlation"],1.)

    def test_links_apply_to_measured_phrase_ends(self):
        from experiments.archive.measure_register import plan

        model = {"trailing_commas":["indeed"],"linked_commas":["and"]}
        words = list(plan("I knew, indeed, and, we met.",model))
        self.assertEqual([w for w,_,end in words if end],["indeed","met"])


class PitchFeedback(unittest.TestCase):
    def test_register_error_ignores_silence_and_octave_jumps(self):
        from experiments.archive.pitch_feedback import register_error

        pitch = np.repeat([np.nan,-1200.,120.,1200.,np.nan],40)
        target = np.full_like(pitch,80.)
        change = register_error(pitch,target,3.)
        np.testing.assert_allclose(change[::40][:2],0.)
        self.assertAlmostEqual(change[100],-40.)
        self.assertTrue(np.all(np.isfinite(change)))
        self.assertEqual(change[-1],0.)

    def test_register_correction_bounds(self):
        from experiments.archive.pitch_feedback import register_error

        targets = np.full(60,500.)
        np.testing.assert_allclose(register_error(np.zeros(60),targets,5.),180.)
        np.testing.assert_allclose(register_error(np.full(60,np.nan),targets,5.),0.)

    def test_all_interpolation_phases(self):
        from experiments.archive.intonation import HALF_PHASE_ROWS, TAPS, interpolate, interpolation_rows

        signal = np.array([32767,-32000,8192,-4096,2000,-400,21,0],dtype=np.int16)
        fraction = np.arange(PHASE_ONE)
        upper = fraction>=PHASE_ONE//2
        quantum = PHASE_ONE//(2*HALF_PHASE_ROWS)
        folded = np.where(upper,(PHASE_ONE-fraction+quantum-1)//quantum,fraction//quantum)
        rows = interpolation_rows()[folded]
        rows[upper] = rows[upper,::-1]
        self.assertEqual(len(signal),TAPS)
        expected = np.rint((rows@signal)/(1<<21)).clip(-32768,32767)
        np.testing.assert_array_equal(interpolate(signal,3*PHASE_ONE+fraction),expected)

    def test_batch_pitch_matches_individual_windows(self):
        from experiments.archive.build_bank import level_and_pitch
        from experiments.archive.expressive_midi import sampled_pitch

        t = np.arange(5200)/RATE
        centres = np.array([659,1200,1780,2500,3330,4540])
        for amplitude in (0,25,5000):
            x = np.rint(amplitude*np.sin(2*np.pi*t*(180+450*t))).astype("<i2")
            expected = [level_and_pitch(x,i)[1] for i in centres]
            np.testing.assert_array_equal(sampled_pitch(x,centres),expected)
        self.assertEqual(len(sampled_pitch(x,centres[:0])),0)

    def test_independent_register_and_vowel(self):
        from experiments.archive.expressive_midi import Expression, HOP
        from experiments.archive.phrase_pitch import CENTER_HZ

        engine = Expression.__new__(Expression)
        engine.units = {"sample":{"start":0}}
        hz = CENTER_HZ*2**(100/1200)
        event = dict(file="sample",at=0,stop=RATE,pitch_targets=[hz,hz],
                     pitch_shape=[[0,RATE],[50,-50]])
        times = np.arange(0,RATE,HOP)
        register,gesture = engine.melody([event],times)
        np.testing.assert_allclose(register,100,atol=.01)
        self.assertGreater(gesture[0],45)
        self.assertLess(gesture[-1],-45)
        del event["pitch_shape"]
        np.testing.assert_array_equal(engine.melody([event],times)[1],0)


    def test_voicing_and_frequency(self):
        from experiments.archive.pitch_feedback import contour

        centres = np.arange(800,4000,176)
        t = np.arange(5000)/RATE
        tone = np.rint(4000*np.sin(2*np.pi*214*t)).astype("<i2")
        pitch,_ = contour(tone,centres)
        np.testing.assert_allclose(pitch,0,atol=.1)
        silence,_ = contour(np.zeros_like(tone),centres)
        self.assertTrue(np.isnan(silence).all())

    def test_preserve_glide_and_skip_breaks(self):
        from experiments.archive.pitch_feedback import residual

        glide = np.linspace(-130,90,60)
        separated = np.r_[glide,np.nan,glide,glide]
        np.testing.assert_allclose(residual(separated,4.5),0,atol=1e-9)
        disturbed = glide.copy()
        disturbed[30] += 50
        moves = residual(disturbed,4.5)
        self.assertLess(moves[30],-40)
        self.assertLess(abs(moves[15]),1)


class PhoneTiming(unittest.TestCase):
    def test_primary_stress_requires_consistent_vowel_count_and_rank(self):
        from inference.frontend.lexical_stress import load

        with TemporaryDirectory() as temp:
            path = Path(temp)/"stress.dict"
            path.write_text("away AH0 W EY1\naway(2) AH0 W EY1 # alternate\n"
                            "conflict K AA1 N F L IH0 K T\nconflict(2) K AH0 N F L IH1 K T\n"
                            "unknown AH0 N OW0 N\nme M IY1\n")
            self.assertEqual(load(path),{("away",2):1})

    def test_accent_preserves_register_and_matches_vowel_contrast(self):
        from experiments.archive.accent import adjust

        base = [[0,10,20],[30,40,50],[20,-20,-25]]
        levels = [[-10,0,-5],[20,8,0],[10,0,-15]]
        profiles = {"l":[[50,60,40],[10,20,25]], "r":[[220,270,280],[20,30,40]],
                    "re1":[[250,300,290],[50,60,70]]}
        pitch,energy = adjust(profiles,1,2,3,base,levels,1.,1.)
        for k,(actual,initial) in enumerate(((pitch,base),(energy,levels))):
            np.testing.assert_allclose(np.mean(actual,axis=0),np.mean(initial,axis=0),atol=1e-9)
            np.testing.assert_allclose(np.subtract(actual[1],actual[0]),profiles["l"][k])
            np.testing.assert_allclose(np.subtract(actual[1],actual[2]),profiles["re1"][k])
        self.assertEqual(adjust(profiles,None,2,3,base,levels,1.,1.),(base,levels))
        self.assertEqual(adjust(profiles,1,2,3,base,levels,0.,0.),(base,levels))
        with self.assertRaises(ValueError):
            adjust(profiles,3,2,3,base,levels,1.,1.)

    def test_accent_reaches_pitch_and_breath(self):
        from experiments.archive.vowel_pitch import shape_events

        phones = list("#ama#")
        sequence = [(dict(phones=[a,b],start=0,stop=4410),False)
                    for a,b in zip(phones,phones[1:])]
        profiles = {key:[0]*3 for key in ("ef","el")}
        energy = {key:[0]*3 for key in ("efM","elM")}
        accent = dict(profiles={"r":[[200]*3,[40]*3]},pitch=1.,level=1.)
        shaped = shape_events(sequence,phones,[4410]*5,[(1,3,"example")],profiles,
                              energy,accent,{("example",2):0})
        levels = [level for u,_ in shaped for _,level in u.get("energy_targets",[])]
        self.assertEqual(levels,[2.]*3+[-2.]*3)
        pitch = [x for u,_ in shaped for x in u["pitch_shape"][1]]
        self.assertEqual((min(pitch),max(pitch)),(-100.,100.))

    def test_prominence_feedback_rejects_unvoiced_and_global_offset(self):
        from experiments.archive.accent import contrast_groups, feedback

        grid = np.arange(60)*441
        events = [{"at":4410,"accent_targets":[[(0,120,3.),(8820,-120,-3.)]]}]
        groups = list(contrast_groups(events))
        values = np.full(len(grid),-40.)
        delta = feedback(groups,grid,values,2,2.)
        self.assertAlmostEqual(delta[10],2.)
        self.assertAlmostEqual(delta[30],-2.)
        self.assertEqual(delta[20],0.)
        np.testing.assert_allclose(delta,feedback(groups,grid,values+10,2,2.))
        values[25:36] = np.nan
        np.testing.assert_array_equal(feedback(groups,grid,values,1,125.),np.zeros(len(grid)))

    def test_prominence_feedback_tracks_a_word_across_notes(self):
        from experiments.archive.accent import contrast_groups
        from experiments.archive.vowel_pitch import shape_events

        phones = list("#ama#")
        sequence = [(dict(phones=[a,b],start=100,stop=4510),False)
                    for a,b in zip(phones,phones[1:])]
        profiles = {key:[0]*3 for key in ("ef","el")}
        energy = {key:[0]*3 for key in ("efM","elM")}
        accent = dict(profiles={"r":[[200]*3,[40]*3]},pitch=.5,level=.5,feedback=1.)
        shaped = shape_events(sequence,phones,[4410]*5,[(1,3,"example")],profiles,
                              energy,accent,{("example",2):0})
        events = [dict(u,at=i*4410+500) for i,(u,_) in enumerate(shaped)]
        self.assertEqual(list(contrast_groups(events)),[[(5010,100.,2.),(13830,-100.,-2.)]])

    def test_hold_report_requires_identical_selection(self):
        from experiments.archive.measure_holds import changed_words

        words = [dict(generated_start=0.,generated_end=.10),
                 dict(generated_start=.10,generated_end=.20)]
        note = dict(file="a",at=round(.09*RATE),gate=round(.04*RATE))
        self.assertEqual(changed_words(words,[note],[dict(note,gate=note["gate"]+10)]),set())
        self.assertEqual(changed_words(words,[note],[dict(note,gate=note["gate"]+100)]),{1})
        with self.assertRaises(ValueError):
            changed_words(words,[note],[dict(note,file="b")])

    def test_tail_hold_counts_source_already_past_loop_end(self):
        from experiments.archive.expressive_midi import Expression
        voice = Expression.__new__(Expression)
        voice.model = {"transition_repeats": 5}
        unit = dict(loop=[500, 1000], stop=1450)
        self.assertEqual(voice.transition_hold(unit, RATE), 2050)
        self.assertEqual(voice.transition_hold(unit, 1700), 1700)
        self.assertEqual(voice.transition_hold(dict(unit, stop=3600), RATE), 0)
        voice.model = {}
        self.assertEqual(voice.transition_hold(unit, RATE), round(.105*RATE))

    def test_loop_similarity_penalizes_level_changes(self):
        from experiments.archive.transition_sustain import similarity
        signal = np.tile(np.sin(np.linspace(0, 2*np.pi, 400, endpoint=False)), 3)
        self.assertAlmostEqual(similarity(signal, (400, 800)), 1)
        signal[600:] *= .5
        self.assertAlmostEqual(similarity(signal, (400, 800)), .8)

    def test_residual_gate_is_bounded_and_loop_only(self):
        from experiments.archive.expressive_midi import Expression

        voice = Expression.__new__(Expression)
        voice.model = {}
        unit = dict(loop=[400,1200])
        gate = round(.040*RATE)
        self.assertEqual(voice.residual_gate(unit,gate,RATE),gate)
        voice.model["residual_gate"] = .5
        self.assertEqual(voice.residual_gate({},gate,RATE),gate)
        self.assertEqual(voice.residual_gate(unit,gate,.070*RATE),gate)
        self.assertEqual(voice.residual_gate(unit,gate,.110*RATE),round(.060*RATE))
        self.assertEqual(voice.residual_gate(unit,gate,RATE),round(.100*RATE))
        for bad in (-.1, 1.1, float("nan")):
            voice.model["residual_gate"] = bad
            with self.assertRaises(ValueError):
                voice.residual_gate(unit,gate,RATE)

    def test_local_gate(self):
        from experiments.archive.expressive_midi import Expression

        voice = Expression.__new__(Expression)
        voice.releases = {}
        voice.model = {"local_gate_weight":1.}
        loop = dict(start=200,stop=round(.075*RATE)+200,loop=[400,1200])
        requested = round(.100*RATE)
        self.assertEqual(voice.local_gate(loop,requested,0,False),requested)
        self.assertEqual(voice.local_gate(loop,requested,0,True),round(.028*RATE))
        self.assertEqual(voice.local_gate(loop,requested,.05*RATE,True),round(.062*RATE))
        self.assertEqual(voice.local_gate(loop,requested,.15*RATE,True),requested)
        voice.model["local_gate_weight"] = .5
        self.assertEqual(voice.local_gate(loop,requested,0,True),round(.064*RATE))
        voice.model["local_gate_weight"] = 2
        with self.assertRaises(ValueError):
            voice.local_gate(loop,requested,0,True)

    def test_single_gate_keeps_clause_end_and_leaves_other_syllables_alone(self):
        from experiments.archive.expressive_midi import Expression

        voice = Expression.__new__(Expression)
        voice.model = dict(single_gate_weight=.5,keep_final_gate=True)
        loop = dict(start=100,stop=100+round(.075*RATE),loop=[400,1200])
        requested = round(.100*RATE)
        self.assertEqual(voice.local_gate(loop,requested,0,False),round(.064*RATE))
        self.assertEqual(voice.local_gate(loop,requested,0,False,final=True),requested)
        self.assertEqual(voice.local_gate(loop,requested,0,True),requested)
        self.assertEqual(voice.local_gate(loop,requested,requested,False),requested)
        voice.model["single_gate_weight"] = 1.1
        with self.assertRaises(ValueError):
            voice.local_gate(loop,requested,0,False)

    def test_gate_trim_cannot_spend_another_words_slack(self):
        from experiments.archive.word_clock import trim_gates

        def unit(a,b,span,**extra):
            return dict(phones=[a,b],start=100,stop=100+span,frames=200+span,**extra),False

        # A word starts and ends halfway between adjacent phone centres.
        seq = [unit("#","a",1000),unit("a","a",500,nucleus=True,gate_reduction=350),
               unit("a","i",1000),unit("i","i",500,nucleus=True,gate_reduction=350),
               unit("i","#",100)]
        words = [(1,1,"a"),(2,2,"e")]
        result = trim_gates(seq,words,[1000]*4,5)
        reduction = 500-round(.005*RATE)
        self.assertEqual(result[1][0]["frames"],700-reduction)
        self.assertEqual(result[1][0]["stop"],600-reduction)
        self.assertEqual(result[3],seq[3])
        self.assertEqual(seq[1][0]["frames"],700)
        self.assertEqual(trim_gates(seq,words,[1000]*4,0)[1][0]["frames"],350)
        with self.assertRaises(ValueError):
            trim_gates(seq,words,[1000]*4,-1)

    def test_gate_measurement_requires_matching_consonants(self):
        from experiments.archive.measure_single_gate import compare
        key = ("06-0001",0,"cat")
        ref = [("k",90),("a",110),("t",80)]
        actual = [("k",70),("a",160),("t",60)]
        rows = compare([key],[{key:(ref,actual)},{key:(ref,ref)}])
        np.testing.assert_array_equal(rows,[[[-20,50,-20,10],[0,0,0,0]]])
        with self.assertRaises(ValueError):
            compare([key],[{key:(ref,actual[:-1])}])

    def test_cycle_retiming_preserves_edges_and_period(self):
        from experiments.archive.retime_regions import edit

        for rate in (RATE,RATE//2):
            x = np.rint(8000*np.sin(np.arange(round(.1*rate))*2*np.pi*210/rate)).astype("<i2")
            edge = round(.004*rate)
            for sign in (-1,1):
                y,delta = edit(x,rate,0,len(x),sign*.012*rate)
                self.assertGreater(delta*sign,0)
                self.assertEqual(len(y),len(x)+delta)
                np.testing.assert_array_equal(y[:edge],x[:edge])
                np.testing.assert_array_equal(y[-edge:],x[-edge:])
                self.assertLess(max(abs(np.diff(y))),1.05*max(abs(np.diff(x))))
            self.assertEqual(edit(x,rate,0,edge,.012*rate)[1],0)
            self.assertEqual(edit(x*0,rate,0,len(x),.012*rate)[1],0)

    def test_vowel_duration_context(self):
        from experiments.archive.vowel_duration import adjust, compact

        data = {"tracks":[1],"groups":{"1a":[100,-240],"1z":[100,240],
                                        "1zo5":[100,0],"0z":[1,900]}}
        model = compact(data)
        self.assertEqual(model["duration_tracks"],[1])
        values = model["vowel_duration"]
        self.assertNotIn("0z",values)
        lengths = [4410]*4
        self.assertEqual(adjust(values,"mama",lengths,False),lengths)
        planned = adjust(values,"mama",lengths,True)
        self.assertLess(planned[1],lengths[1])
        self.assertEqual(planned[3],lengths[3])
        self.assertEqual(planned[::2],lengths[::2])
        self.assertGreater(adjust(values,"mamat",lengths+[4410],True)[3],4410)
        self.assertEqual(lengths,[4410]*4)

    def test_sustain_pitch_only_ranks_eligible_joins(self):
        from experiments.archive.expressive_midi import Expression

        engine = Expression.__new__(Expression)
        engine.detune = 96
        engine.releases = {}
        engine.model = {"duration_scale":1.,"sustain_pitch_weight":1.2}
        phones = list("#mat#")
        def unit(a,b,hz):
            return dict(phones=[a,b],start=0,stop=2205,frames=2500,pitch_start=hz,pitch_end=hz)
        sequence = [(unit(a,b,210),False) for a,b in zip(phones,phones[1:])]
        engine.nuclei = {"a":[dict(unit("a","a",hz),nucleus=True,loop=[750,1400])
                              for hz in (240,200,205)]}
        engine.insertion_cost = lambda left,u,right,deficit: {240:1.,200:6.,205:2.}[u["pitch_start"]]
        def chosen(target):
            result = engine.lengthen(sequence,phones,[4410]*5,[(1,3,"mat")],[0,target,target,target,0])
            return [u["pitch_start"] for u,_ in result if u.get("nucleus")]
        self.assertEqual(chosen(200),[205])
        self.assertEqual(chosen(240),[240])
        self.assertEqual(chosen(125),[205])
        self.assertEqual(engine.sustain_penalty(engine.nuclei["a"][1],202),0)
        engine.model.pop("sustain_pitch_weight")
        self.assertEqual(chosen(200),[240])

    def test_phrase_final_vowel_placement(self):
        from experiments.archive.expressive_midi import Expression

        voice = Expression.__new__(Expression)
        voice.releases = {}
        voice.model = {"duration_scale":1.}
        phones = list("#amət#")
        durations = [4410,4410,4410,8820,4410,4410]

        def region(a,b,span):
            return dict(phones=[a,b],start=0,stop=span,pitch_start=210,pitch_end=210)

        sequence = [(region(a,b,n),False) for a,b,n in
                    zip(phones,phones[1:],[4410,4410,3308,3308,4410])]
        voice.nuclei = {p:[dict(region(p,p,4410),nucleus=True)] for p in "aə"}
        voice.insertion_cost = lambda *args: 1.
        def selected():
            result = voice.lengthen(sequence,phones,durations,[(1,4,"example")])
            return [u["phones"][0] for u,_ in result if u.get("nucleus")]

        self.assertEqual(selected(),["a"])
        voice.model["final_vowel_weight"] = 1.
        self.assertEqual(selected(),["ə"])

    def test_compact_boundaries(self):
        from experiments.archive.phone_timing import attach, encode

        units = [dict(file="a",phones=["#","s","ɛ"]),dict(inhale=True),
                 dict(nucleus=True),dict(file="b",phones=["ɛ","d"])]
        positions = {"a":[0.,.35],"b":[1.]}
        encoded = encode(units,positions)
        self.assertEqual(len(encoded),3)
        attach(units,encoded,.8)
        np.testing.assert_allclose(units[0]["fractions"],positions["a"],atol=.008)
        self.assertEqual(units[-1]["fractions"],[1.])
        for bad in (encoded[:-1],encoded+"A"):
            with self.assertRaises(ValueError):
                attach(units,bad,0)

    def test_missing_pair_preserves_contours(self):
        from experiments.archive.expressive_midi import Expression

        def region(a,b,fallback):
            return dict(phones=[a,b],start=0,stop=4410,pitch_start=0,pitch_end=0),fallback
        seq = [region("#","a",False),region("a","#",True),
               region("#","i",True),region("i","#",False)]
        expression = Expression.__new__(Expression)
        expression.releases = {}
        expression.stress = None
        expression.model = {"vowel_shapes":{"bs":[0,30,0],"es":[0,-30,0]},
                            "open_vowel_ms":65}
        result = list(expression.annotate(seq,["#","a","i","#"],[4410]*4,
                     [(1,1,"a"),(2,2,"i")],iter([("a",230),("i",190)])))
        self.assertEqual([v for _,_,v in result],[[0,230],[230,0],[0,190],[190,0]])
        self.assertTrue(all("pitch_shape" in u for u,_,_ in result))


class PhraseNetwork(unittest.TestCase):
    def test_quantized_adjustments_preserve_edges_and_order(self):
        from experiments.archive.phrase_net import adjust, pack, unpack

        params = [np.zeros(shape) for shape in [(108,40),(40,),(40,16),(16,),(16,2),(2,)]]
        params[-1][:] = [2.,-2.]
        model = dict(duration=1.,pitch=1.)
        inputs = (["one"],".",["#","a","#"],[(1,1,"one")],[40,100,40],
                  [("one",200.)],{},{})
        weights = unpack(pack(params))
        lengths,targets = adjust(model,weights,*inputs)
        self.assertEqual(lengths,[40,128,40])
        self.assertAlmostEqual(targets[0][1],200.*2**(-150/1200))
        self.assertEqual(adjust(dict(duration=0.,pitch=0.),weights,*inputs),
                         ([40,100,40],[("one",200.)]))
        with self.assertRaises(ValueError):
            adjust(dict(duration=2.,pitch=0.),weights,*inputs)
        with self.assertRaises(ValueError):
            unpack(pack(params[:-1]))

    def test_training_masks_missing_pitch_and_excludes_held_out_tracks(self):
        from experiments.archive.phrase_net import train, fit, predict, unpack, pack
        from experiments.archive.book_cases import audit_bank

        x = np.zeros((24,108),np.float32)
        y = np.ones((24,2),np.float32)
        y[::2,1] = np.nan
        _,params = next(train(x,y,1))
        self.assertTrue(np.isfinite(predict(unpack(pack(params)),x)).all())
        with self.assertRaises(ValueError):
            fit(np.array([13]*len(x)),x,y,1)
        for tracks in ([],[22]):
            bank = dict(units=[],phrase_model=dict(phrase_net=dict(tracks=tracks)))
            with self.assertRaisesRegex(ValueError,"network training"):
                audit_bank(None,bank,{22})


class PitchContext(unittest.TestCase):
    def test_step_pitch_masks_unshared_voicing(self):
        from experiments.archive.measure_steps import common_pitch

        tracks = [[150.,180.,220.],[100.,np.nan,210.],[np.nan,250.,230.]]
        self.assertEqual(common_pitch(tracks),[220.,210.,230.])
        self.assertEqual(common_pitch([[150.,np.nan],[np.nan,180.]]),[None,None])

    def test_word_steps_require_shared_adjacent_voicing(self):
        from experiments.archive.measure_steps import steps, compare

        def row(index, hz, generated):
            return dict(case="a",index=index,word=str(index),
                        original_pitch_hz=hz,generated_pitch_hz=generated)

        first = steps([row(1,125,250),row(2,250,125),row(3,200,""),row(4,130,130),
                       row(6,250,250)])
        second = steps([row(1,125,125),row(2,250,250),row(3,200,200)])
        self.assertEqual(len(first),1)
        a,b = compare([first,second])
        self.assertEqual((a["direction"],a["median_error"]),(0.,2400.))
        self.assertEqual((b["direction"],b["median_error"]),(1.,0.))
        with self.assertRaises(ValueError):
            compare([first,steps([row(1,130,125),row(2,250,250)])])


    def test_pitch_edges_preserve_word_centre(self):
        from experiments.archive.context_pitch import contour

        baseline = [10,-30,-60]
        model = {"bias":[12,-15], "s+":[6,4]}
        self.assertEqual(contour(model, ["bias","s+","unseen"], baseline), [-12,-30,-41])
        self.assertEqual(contour({"bias":[900,-900]}, ["bias"], baseline), [150,-30,-210])
        self.assertEqual(baseline, [10,-30,-60])
        self.assertIsNone(contour(model, ["bias"], None))

    def test_pitch_features_distinguish_context(self):
        from experiments.archive.context_pitch import terms_for

        first = terms_for("reading",0,3,0,2,0,"ɹ","iː","d",.13)
        last = terms_for("reading",2,3,1,2,0,"d","ɪ","ŋ",.08)
        self.assertIn("bf",first)
        self.assertIn("s+",first)
        self.assertIn("el",last)
        self.assertIn("s-",last)

    def test_pitch_training_excludes_reserved_tracks(self):
        import json
        from experiments.archive.context_energy import observations
        from experiments.archive.context_pitch import terms_for

        with TemporaryDirectory() as name:
            root = Path(name)
            (root/"clips.json").write_text(json.dumps([{"role":"inventory","track":13}]))
            with self.assertRaises(ValueError):
                list(observations(root,{}, {},pitch_features=terms_for))


class Inhalation(unittest.TestCase):
    def test_air_measure_ignores_both_edges(self):
        from experiments.archive.measure_air import profile

        db = np.full(24, -75.)
        db[:5] = db[-5:] = -5.
        self.assertIsNone(profile(db, 0, .23))
        self.assertEqual(profile(db, 0, .24), [-60.]*6)
        db[8:12] = -37.
        self.assertEqual(profile(db, 0, .24)[0], -37.)

    def test_phrased_air_preserves_surrounding_controls(self):
        from experiments.archive.inhalation import schedule, shape_air

        unit = dict(file="quiet",frames=RATE//5,phones=["#","#"],selector=65,key=30,velocity=127)
        profile = dict(levels={"quiet":-37},stop=-51,comma=-39,long_comma=-37,other=-41)
        self.assertIsNone(schedule([unit],0,round(.22*RATE),",",2,profile=profile))
        short = schedule([unit],0,RATE//4,",",2,profile=profile)
        self.assertEqual(short["air_db"],-2)
        event = schedule([unit],0,RATE,".",3,profile=profile)
        self.assertEqual(event["air_db"],-14)
        first = event["at"]
        last = first+event["frames"]
        cc = 0xb0 | CHANNEL
        messages = [(0,[cc,2,79]),(first,[cc,2,87]),(first+1,[cc,53,12]),
                    (first+2,[cc,2,81]),(last+1,[cc,2,75])]
        score = dict(events=[event],messages=messages)
        shape_air(score,lambda t:t)
        self.assertEqual(score["messages"],[messages[0],(first,[cc,2,16]),messages[2],
                                           (last,[cc,2,81]),messages[-1]])
        profile["stop"] = -32
        with self.assertRaises(ValueError):
            schedule([unit],0,RATE,".",3,profile=profile)

    def test_minimum_rest_for_inferred_breath(self):
        from experiments.archive.inhalation import schedule, minimum_rest, PROFILE_MARGIN

        unit = dict(file="quiet",frames=RATE//5,phones=["#","#"],selector=65,key=30,velocity=127)
        profile = dict(levels={"quiet":-37},long_comma=-37)
        choices = [dict(unit,frames=RATE//3),unit]
        limit = minimum_rest(choices)
        self.assertIsNone(schedule(choices,0,limit-1,",",8,profile=profile))
        event = schedule(choices,0,limit,",",8,profile=profile)
        self.assertEqual(event["at"],PROFILE_MARGIN)
        self.assertEqual(event["at"]+event["frames"],limit-PROFILE_MARGIN)

    def test_only_inside_rest(self):
        from experiments.archive.inhalation import schedule

        unit = dict(file="inhale.wav",frames=RATE//5,phones=["#","#"],selector=65,key=30,velocity=127)
        self.assertIsNone(schedule([unit],0,RATE//4,".",6))
        self.assertIsNone(schedule([unit],0,RATE//2,",",2))
        item = schedule([unit],100,RATE//2,".",6)
        self.assertGreater(item["at"],100)
        self.assertLess(item["at"]+item["frames"],RATE//2)
        self.assertEqual(item["pitch_targets"],[0.,0.])

    def test_cut_and_reserved_chapter(self):
        from experiments.archive.inhalation import prepare

        noise = np.random.default_rng(42).normal(0,650,RATE)
        unit,pcm = prepare(noise,1,0,RATE//4,0)
        self.assertEqual(unit["storage_rate"],RATE//2)
        self.assertEqual(len(pcm)*2,unit["frames"])
        active = np.flatnonzero(pcm)
        self.assertTrue(pcm[active[0]]>0 and pcm[active[-1]]>0)
        self.assertEqual((pcm[0],pcm[-1]),(0,0))
        with self.assertRaises(ValueError):
            prepare(noise,13,0,RATE//4,0)


class TransitionUsage(unittest.TestCase):
    def test_aspirated_variant_cannot_replace_regular_diphone(self):
        from experiments.archive.transition_usage import replacement_order

        units = [dict(file="plain", phones=["t", "a"], storage_bytes=90),
                 dict(file="air", phones=["t", "a"], storage_bytes=90, aspirated=True)]
        for preferred in ("plain", "air"):
            self.assertEqual(replacement_order(units, {preferred: 12}), [])

    def test_link_spans_skip_sustain_and_count_fallback_once(self):
        from inference.frontend.text import SILENCE
        from experiments.archive.link_usage import spans

        path = [({"phones": ["a", "b"]}, False), ({"nucleus": True}, False),
                ({"phones": ["b", SILENCE]}, True), ({"phones": [SILENCE, "c"]}, True),
                ({"phones": ["c", "d", "e", "f"]}, False)]
        self.assertEqual(list(spans(path)), [(0, 1), (2, 5)])

    def test_span_cost_charges_only_completed_words_inside_recordings(self):
        from experiments.archive.speech import span_cost, word_spans

        unit = dict(start=10,anchors=[1000,3000,5000],stop=6010)
        parts = word_spans([unit],0,4,[100]*5,{0,2,3})
        self.assertEqual(parts,[(500,True),(3500,True),(1500,True),(500,False)])
        cost,tail = span_cost(parts,0,[3500,1500],-1)
        self.assertEqual((cost,tail),(0.,500))
        self.assertEqual(span_cost([(1000,False)],500,[3500],0),(0.,1500))
        self.assertEqual(span_cost([(2000,True)],1500,[3500],0),(0.,0.))

    def test_selection_report_includes_only_words_around_sequence_edits(self):
        from experiments.archive.measure_holds import selection_words

        words = [dict(generated_start=i+.1,generated_end=i+.9) for i in range(5)]
        events = [dict(file=k,at=i*RATE) for i,k in enumerate("abcde")]
        self.assertEqual(selection_words(words,events,events),set())
        self.assertEqual(selection_words(words,events,events[:2]+events[3:]),{1,2})
        self.assertEqual(selection_words(words,events,events[1:]),{0})
        self.assertEqual(selection_words(words,events,events[:-1]),{3,4})
        inserted = events[:3]+[dict(file="new",at=3*RATE)]+events[3:]
        self.assertEqual(selection_words(words,events,inserted),{2})

    def test_span_bridge_uses_recorded_half_lengths(self):
        from experiments.archive.speech import word_spans

        units = [dict(start=1,stop=1201),dict(start=100,stop=800)]
        self.assertEqual(word_spans(units,1,2,[10]*3,{1}),[(1200,True),(700,False)])

    def test_span_weight_selects_duration_across_two_joins(self):
        from unittest.mock import patch
        from experiments.archive.speech import choose_phrase

        phones = list("#ab#")
        def unit(labels,key,length):
            return dict(phones=list(labels),key=key,velocity=100,start=0,stop=length)
        inventory = {tuple("#a"):[unit("#a",1,4000)],tuple("ab"):[unit("ab",2,4000)],
                     tuple("b#"):[unit("b#",3,12000),unit("b#",4,4000)]}
        with patch('experiments.archive.speech.cost',return_value=0.):
            for weight,key in [(0.,3),(2.,4)]:
                path = choose_phrase(phones,inventory,[210]*4,[4000]*4,[(1,2,"word")],
                                     span_weight=weight)
                self.assertEqual(path[-1][0]["key"],key)
            for invalid in (-1.,float("nan"),float("inf")):
                with self.assertRaises(ValueError):
                    choose_phrase(phones,inventory,[210]*4,[4000]*4,span_weight=invalid)

    def test_link_reward_requires_both_complete_phones(self):
        from unittest.mock import patch
        from experiments.archive.speech import choose_phrase

        phones = list("#abcd#")
        words = [(1, 2, "one"), (3, 4, "two")]
        inventory = {tuple(key): [dict(phones=list(key), key=i, velocity=100, file=key)]
                     for i, key in enumerate(("#abc", "cd#", "#a", "abcd", "d#"))}

        def choose(weight):
            with patch('experiments.archive.speech.cost', return_value=0.):
                path = choose_phrase(phones, inventory, [180]*6, [500]*6, words,
                                     link_weight=weight)
            return [unit["file"] for unit, _ in path]

        self.assertEqual(choose(0), ["#abc", "cd#"])
        self.assertEqual(choose(4), ["#a", "abcd", "d#"])
        for invalid in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                choose(invalid)

    def test_replacement_keeps_diphones_and_dedicated_regions(self):
        from experiments.archive.transition_usage import replacement_order

        def unit(name, phones, size=100, **extra):
            return dict(file=name, phones=list(phones), storage_bytes=size, **extra)

        units = [unit("a", "ab"), unit("b", "ab"), unit("c", "bc"),
                 unit("d", "abc"), unit("e", "cde", 200),
                 unit("f", "abc", lexemes=["word"]), unit("g", "aaa", loop=True),
                 unit("h", "abc", inhale=True), unit("i", "aaa", nucleus=True)]
        self.assertEqual(replacement_order(units, {"a": 7, "b": 1}), [4, 3, 1])

    def test_split_pairs_exclude_real_pauses(self):
        from experiments.archive.transition_usage import fallback_pairs

        events = [dict(phones=p,fallback=i<4) for i,p in enumerate(
            [("p","#"),("#","m"),("m","#"),("#","i"),("i","#"),("#","s")])]
        self.assertEqual(list(fallback_pairs(events)),[("p","m"),("m","i")])

    def test_observed_join_boundaries(self):
        from experiments.archive.transition_usage import missing_spans

        units = {"a":dict(phones=["#","s"]), "b":dict(phones=["s","ɛ"]),
                 "c":dict(phones=["ɛ","d"]), "d":dict(phones=["d","#"]),
                 "e":dict(phones=["ɛ","ɛ"],nucleus=True)}
        inventory = {("s","ɛ","d")}
        spans = list(missing_spans("abcd",units,inventory))
        self.assertIn(("#","s","ɛ","d"),spans)
        self.assertNotIn(("s","ɛ","d"),spans)
        self.assertEqual(list(missing_spans("dab",units,inventory)),[("#","s","ɛ")])
        self.assertEqual(list(missing_spans("bec",units,inventory)),[])


class RegionLayout(unittest.TestCase):
    def test_velocity_does_not_allow_simultaneous_reuse(self):
        from experiments.archive.bank import KEY_COUNT
        from experiments.archive.region_layout import allocate

        units = [dict(phones=["a","b"]) for _ in range(KEY_COUNT)]
        units[1] = dict(phones=["c","d"])
        units.append(dict(phones=["b","e"]))
        order,conflicts = allocate(units)
        self.assertEqual(conflicts,[1,0])
        self.assertEqual(order[0],1)
        self.assertEqual(order[-1],KEY_COUNT)
        self.assertEqual(sorted(order),list(range(len(units))))

    def test_direct_retrigger_preserves_release_and_later_spacing(self):
        from experiments.archive.midi_speech import DIN_FRAMES
        from experiments.archive.speech import protect_direct_releases

        events = [dict(at=t, key=k, velocity=v, frames=1000)
                  for t,k,v in [(0,60,97), (800,60,99), (1550,61,97)]]
        score = dict(events=events, frames=3000, advance=2600)
        protect_direct_releases(score)
        self.assertEqual(events[0]["gate"], 1000)
        self.assertEqual(events[1]["at"], 1000 + DIN_FRAMES)
        self.assertEqual(events[2]["at"] - events[1]["at"], 750)
        self.assertEqual(score["advance"], 2800 + DIN_FRAMES)
        self.assertEqual(score["frames"], 3200 + DIN_FRAMES)
        self.assertEqual(note_messages(score)[1][0], 1000)

    def test_unbent_release_coverage(self):
        from experiments.archive.book_cases import early_releases

        regions = {"x": dict(key=60, frames=4410)}
        note = dict(at=10, frames=4410, file="x")
        score = dict(events=[note], frames=5500)
        self.assertEqual(early_releases(score, regions), [])
        note["frames"] -= 441
        self.assertEqual(early_releases(score, regions)[0]["missing_ms"], 10)
        note.update(sample_increment=2 * PHASE_ONE, frames=2205)
        self.assertEqual(early_releases(score, regions), [])
        note["frames"] -= 441
        self.assertEqual(early_releases(score, regions)[0]["missing_ms"], 10)

    def test_phase_coverage(self):
        from experiments.archive.book_cases import early_releases

        regions = {"x":dict(key=60,frames=4410)}
        note = dict(at=0,frames=4410,file="x")
        score = dict(events=[note],frames=5500,bend_range=2,wheel=[])
        self.assertEqual(early_releases(score,regions),[])
        note["frames"] = 3969
        self.assertEqual(early_releases(score,regions)[0]["missing_ms"],10)
        note["frames"] = 4410
        score["wheel"] = [(0,-4096)]
        self.assertGreater(early_releases(score,regions)[0]["missing_ms"],0)
        note["loop"] = [300,600]
        self.assertEqual(early_releases(score,regions),[])


class VowelEnergy(unittest.TestCase):
    def test_context_training_rejects_reserved_chapters(self):
        import json
        from experiments.archive.context_energy import observations
        with TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus/"clips.json").write_text(json.dumps([dict(role="inventory",track=13)]))
            with self.assertRaisesRegex(ValueError,"inventory"):
                list(observations(corpus,{},{}))

    def test_context_fit_learns_distinct_onset_and_release(self):
        from experiments.archive.context_energy import fit, predict

        rows = [(1,("bias",key),np.array(db)) for _ in range(100)
                for key,db in (("la",[3,0,-3]),("li",[-3,0,3]))]
        model = fit(rows)
        a = predict(model,("bias","la","missing"))
        i = predict(model,("bias","li"))
        self.assertGreater(a[0],a[-1])
        self.assertLess(i[0],i[-1])
        self.assertEqual(a[1],0)

    def test_context_levels_include_both_sides_of_a_word(self):
        from experiments.archive.vowel_pitch import shape_events
        width = RATE//10
        phones = list("#naɹ#")
        sequence = [(dict(start=15,stop=15+width,phones=phones[i:i+2]),False)
                    for i in range(4)]
        model = {"bias":[-5,0,-5],"ln":[8,1,0],"rɹ":[0,2,7],"wa":[3,4,5]}
        shaped = shape_events(sequence,phones,[width]*5,[(1,1,"n"),(2,2,"a"),(3,3,"r")],
                              {},{"msM":[0,0,0]},context_levels=model)
        db = [v for unit,_ in shaped for _,v in unit.get("energy_targets",[])]
        np.testing.assert_allclose(db,[.6,.7,.7])

    def test_syllable_gain_ignores_silence_and_high_frequency_noise(self):
        from experiments.archive.breath import syllable_gain, STEP

        t = np.arange(RATE)/RATE
        grid = np.arange(0,RATE,STEP)
        control = np.zeros(len(grid))
        for hz in (200,7500):
            x = np.sin(2*np.pi*hz*t)*np.where(t<.5,5000,1500)
            gain = syllable_gain(x,grid,control,.6)
            if hz==200:
                self.assertGreater(gain[42],0)
                self.assertLess(gain[58],0)
            else:
                np.testing.assert_allclose(gain,0)
        np.testing.assert_allclose(syllable_gain(t*0,grid,control,.6),0)

    def test_targets_span_notes_without_duplicating_the_shared_centre(self):
        from inference.frontend.text import SILENCE
        from experiments.archive.vowel_pitch import shape_events

        width = RATE//10
        phones = [SILENCE,"a",SILENCE]
        sequence = [(dict(start=15,stop=15+width,phones=phones[i:i+2]),False)
                    for i in range(2)]
        shaped = shape_events(sequence,phones,[width]*3,[(1,1,"a")],{},
                              {"esM":[10,0,-30]})
        points = [(i*width+t-15,db) for i,(unit,_) in enumerate(shaped)
                  for t,db in unit["energy_targets"]]
        np.testing.assert_allclose(points,[(.65*width,1),(width,0),(1.35*width,-3)])
        self.assertNotIn("energy_targets",sequence[0][0])

    def test_breath_returns_to_neutral_in_pause(self):
        from experiments.archive.breath import envelope_control, NEUTRAL

        score = {"messages":[(5,[ON,60,100])]}
        marks = [int(RATE*t) for t in (.1,.2,.8,.9)]
        envelope_control(score,np.full(RATE,3000),marks,[6,6,-6,-6],
                         {"vowels":{"msM":[0,0,0]},"strength":.45})
        cc = [(t,p[2]) for t,p in score["messages"] if p[0]==0xb0|CHANNEL]
        self.assertEqual(cc[0],(0,NEUTRAL))
        self.assertEqual(cc[-1][1],NEUTRAL)
        self.assertEqual([v for t,v in cc if t<RATE//2][-1],NEUTRAL)
        self.assertTrue(any(v>NEUTRAL for t,v in cc if t<RATE//2))
        self.assertTrue(any(v<NEUTRAL for t,v in cc if t>RATE//2))
        self.assertIn((5,[ON,60,100]),score["messages"])

    def test_energy_comparison_keeps_missing_short_vowels_in_alignment(self):
        from experiments.archive.measure_vowel_energy import matched

        left = [("a",None),("i",[1,2,3]),("u",[4,5,6])]
        right = [("a",[2,3,4]),("i",[3,4,5]),("u",None)]
        self.assertEqual(list(matched(left,right)),[([1,2,3],[3,4,5])])


class ClauseSyntax(unittest.TestCase):
    def test_subtree_extent_and_bad_heads(self):
        from experiments.archive.clause_syntax import spans

        tree = (("DET",1,"det"),("NOUN",2,"nsubj"),("VERB",-1,"root"))
        self.assertEqual(spans(tree),[[0,0],[0,1],[0,2]])
        with self.assertRaises(ValueError):
            spans((("NOUN",1,"dep"),("VERB",0,"dep")))
        with self.assertRaises(ValueError):
            spans((("NOUN",3,"dep"),))

    def test_punctuation_respects_existing_clauses_and_word_order(self):
        from experiments.archive.clause_syntax import matrix, punctuate

        def parse(words):
            return (("DET",1,"det"),("NOUN",2,"nsubj"),
                    ("VERB",-1,"root"),("ADV",2,"advmod"))

        text = "The sun rose slowly, it shone."
        size = matrix(text.split()[:4],parse).shape[1]
        model = dict(weights=[100]+[0]*(size-1),rank=[0]*size)
        self.assertEqual(punctuate(text,parse,model),"the sun, rose slowly, it shone.")
        model["weights"][0] = -100
        self.assertEqual(punctuate(text,parse,model),text.lower())

    def test_location_fit_distinguishes_positions_within_clause(self):
        from experiments.archive.clause_syntax import decision, fit_locations

        values = np.array([[1.,0.],[1.,1.],[1.,0.]])
        target = np.array([False,True,False])
        coefficients = fit_locations([(values,target)]*4)
        risk,index = decision(values,[0,0],coefficients)
        self.assertEqual(index,3)
        self.assertAlmostEqual(risk,.875)


class PhraseBreak(unittest.TestCase):
    def test_training_requires_adjacent_interior_words(self):
        from experiments.archive.phrase_break import examples
        aligned = [(0,.1,"she"),(.1,.2,"ran"),(.5,.6,"with"),(.6,.7,"me")]
        self.assertEqual([gap for _,gap in examples("she ran with me",aligned)],[300])
        self.assertEqual(list(examples("she ran, with me",aligned)),[])
        self.assertEqual(list(examples("she ran past me",aligned)),[])

    def test_clause_pause_and_exact_location_are_distinct(self):
        from experiments.archive.phrase_break import clause_report
        from inference.frontend.lexical_features import features

        words = ["she","ran","with","me"]
        weights = [0]*len(features(words,2))
        rows = [(1,words,[0,120,0]),(1,words,[0,0,150]),(1,words,[0,0,0])]
        self.assertEqual(clause_report(rows,[weights],.5),
                         dict(clauses=3,selected=3,paused=2,located=1))
        self.assertEqual(clause_report(rows,[weights],.6)["selected"],0)

    def test_spread_boundary_time_without_extra_phones(self):
        from inference.frontend.lexical_features import features
        from experiments.archive.phrase_break import lengthen

        words = ["she","ran","with","me"]
        model = {"ms":100,"weights":[0]*len(features(words,2))}
        durations = [500,10000,2000,3000,4000,500]
        spans = [(i,i,w) for i,w in enumerate(words,1)]
        changed = lengthen(words,spans,durations,model)
        self.assertEqual(changed[1],10000+round(.28*.048*RATE))
        self.assertEqual(changed[2],2480)
        self.assertEqual(changed[3:],durations[3:])
        self.assertEqual(changed[0],500)
        model["weights"][0] = -100
        self.assertEqual(lengthen(words,spans,durations,model),durations)

    def test_exclude_reserved_tracks(self):
        from experiments.archive.book_cases import audit_bank
        from experiments.archive.phrase_break import observations
        from experiments.archive.phone_envelope import RESERVED
        import json

        track = next(iter(RESERVED))
        with TemporaryDirectory() as root:
            (Path(root)/"clips.json").write_text(json.dumps([dict(track=track,role="inventory")]))
            with self.assertRaises(ValueError):
                list(observations(Path(root)))
        data = dict(units=[],phrase_model={"phrase_break":{"tracks":[track]}})
        with self.assertRaisesRegex(ValueError,"phrase break"):
            audit_bank(Path("."),data,RESERVED)


class BendEnvelope(unittest.TestCase):
    def test_expected_upward_bend_lowers_prepared_envelope(self):
        from experiments.archive.bend_envelope import prepare, HOP

        for rate in (RATE,RATE//2):
            t = np.arange(rate//5)/rate
            harmonics = np.arange(1000,3001,100)
            levels = np.exp(-.5*((harmonics-2000)/350)**2)
            pcm = np.rint(2400*(levels@np.cos(2*np.pi*harmonics[:,None]*t))).astype("<i2")
            pcm[0] = pcm[-1] = 0
            def centre(signal):
                power = abs(np.fft.rfft(signal*np.hanning(len(signal))))**2
                return np.fft.rfftfreq(len(signal),1/rate)@power/power.sum()

            bends = np.full(RATE//5//HOP+1,150.)
            np.testing.assert_array_equal(prepare(pcm,rate,bends,0.),pcm)
            raised = prepare(pcm,rate,-bends,1.)
            lowered = prepare(pcm,rate,bends,1.)
            self.assertLess(centre(lowered),centre(pcm)-50)
            self.assertGreater(centre(raised),centre(pcm)+50)
            for signal in (raised,lowered):
                self.assertEqual(len(signal),len(pcm))
                np.testing.assert_array_equal(signal[[0,1,-2,-1]],pcm[[0,1,-2,-1]])

    def test_neutral_replay_remaps_gate_release_and_controller(self):
        from experiments.archive.measure_bend_spectrum import neutral

        score = dict(events=[dict(at=50,gate=80,frames=100)],wheel=[(0,3000)],
                     breath=[(40,95)],balance=[(70,12)],filter_changes=[(65,80,100)],frames=200)
        replay = neutral(score,2*PHASE_ONE*np.arange(200))
        self.assertEqual(replay["events"],[dict(at=100,gate=160,frames=180)])
        self.assertEqual(replay["breath"],[(80,95)])
        self.assertEqual(replay["balance"],[(140,12)])
        self.assertEqual(replay["filter_changes"],[(130,80,100)])
        self.assertEqual(replay["wheel"],[])
        self.assertEqual(score["events"][0]["gate"],80)


class BendTiming(unittest.TestCase):
    def test_compensation_is_bounded_and_preserves_clause_edges(self):
        from experiments.archive.expressive_midi import Expression
        from experiments.archive.phrase_pitch import CENTER_HZ

        engine = Expression.__new__(Expression)
        engine.bend_range = 3
        engine.model = {}
        durations = [50,1000,2000,1500,50]
        words = [(1,2,"rise"),(3,3,"fall")]
        targets = [("rise",CENTER_HZ*2),("fall",CENTER_HZ/2)]
        self.assertEqual(engine.source_lengths(durations,words,targets),durations)
        engine.model["bend_timing"] = .5
        result = engine.source_lengths(durations,words,targets)
        up = (1+increment(3)/PHASE_ONE)/2
        down = (1+increment(-3)/PHASE_ONE)/2
        self.assertEqual(result,[50,round(1000*up),round(2000*up),round(1500*down),50])
        self.assertEqual(durations,[50,1000,2000,1500,50])
        with self.assertRaises(ValueError):
            engine.source_lengths(durations,words,targets[::-1])
        engine.model["bend_timing"] = 2
        with self.assertRaises(ValueError):
            engine.source_lengths(durations,words,targets)

    def test_interior_allowance_tracks_word_span_and_preserves_clause_end(self):
        from experiments.archive.expressive_midi import Expression
        from experiments.archive.phrase_pitch import CENTER_HZ

        engine = Expression.__new__(Expression)
        engine.bend_range = 3
        engine.model = {"interior_ms":40}
        durations = [17,4410,9261,6615,6615,13230,20]
        words = [(1,1,"a"),(2,2,"long"),(3,4,"dark"),(5,5,"night")]
        targets = [(w,CENTER_HZ) for _,_,w in words]
        self.assertEqual(engine.source_lengths(durations,words,targets),
                         [17,4410,10143,7497,7497,13230,20])
        for invalid in (-1,81,float("nan")):
            engine.model["interior_ms"] = invalid
            with self.assertRaises(ValueError):
                engine.source_lengths(durations,words,targets)

    def test_borrow_only_the_quiet_half_of_a_stop(self):
        from experiments.archive.stop_closure import closure_options

        quiet = dict(phones=["n","a","d"],pitch_end=0,level_end=-43,file="quiet")
        loud = dict(quiet,level_end=-20)
        voiced = dict(quiet,pitch_end=213)
        inventory = {("n","a","d"):[quiet,loud,voiced],("a","d"):[quiet]}
        choices = closure_options(inventory,2)
        borrowed, = choices["n","a","t"]
        self.assertEqual(borrowed["phones"],["n","a","t"])
        self.assertEqual(borrowed["recorded_stop"],"d")
        self.assertEqual(borrowed["file"],quiet["file"])
        self.assertEqual(quiet["phones"][-1],"d")
        self.assertNotIn(("a","t"),choices)
        self.assertNotIn(("n","a","p"),choices)
        self.assertNotIn(("n","a","t"),inventory)
        wider = closure_options(inventory,2,other_places=True)
        self.assertGreater(wider["n","a","p"][0]["closure_cost"],borrowed["closure_cost"])

    def test_take_context_distinguishes_internal_and_cross_word_sequences(self):
        from experiments.archive.bank import matches_words
        from experiments.archive.take_context import mask

        anchors = [100,400,700]
        self.assertEqual(mask(anchors,[95,220,480]),3)
        self.assertEqual(mask(anchors,[100,400]),1)
        internal = dict(phones=["d","ʌ","n"],word_mask=0)
        self.assertTrue(matches_words(internal,4,{3,6}))
        self.assertFalse(matches_words(internal,4,{4,6}))
        self.assertTrue(matches_words(dict(internal,word_mask=1),4,{4,6}))
        self.assertTrue(matches_words(dict(phones=["#","a","z"],word_mask=1),0,set()))

    def test_vowel_candidates_reject_reserved_tracks(self):
        from experiments.archive.take_context import mark
        from experiments.archive.vowel_usage import candidates
        import json

        rows = [dict(track=13,role="inventory")]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"clips.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                list(candidates(root,dict(tracks=[13],missing=[])))
            with self.assertRaises(ValueError):
                mark(rows,root,[])

    def test_vowel_requests_include_inserted_hold_once(self):
        from experiments.archive.vowel_usage import requests

        left = dict(phones=["m","ʌ"],track=1,source_stop=450)
        right = dict(phones=["ʌ","tʃ"],track=2,source_start=600)
        held = dict(phones=["ʌ","ʌ"],nucleus=True)
        key = ("m","ʌ","tʃ")
        self.assertEqual(list(requests([(left,False),(held,False),(right,False)])),[(key,True)])
        self.assertEqual(list(requests([(left,False),(right,False)])),[(key,False)])
        self.assertEqual(list(requests([(left,False),(right,True)])),[])
        right.update(track=1,source_start=450)
        self.assertEqual(list(requests([(left,False),(right,False)])),[])

    def test_reused_slot_does_not_hide_a_replaced_take(self):
        from experiments.archive.measure_holds import selection_words

        words = [dict(generated_start=0.,generated_end=.3)]
        left = [dict(file="pcm",at=0,take=(1,1,1000))]
        right = [dict(file="pcm",at=0,take=(2,1,1000))]
        self.assertEqual(selection_words(words,left,right),{0})
        self.assertEqual(selection_words(words,left,left),set())

    def test_vowel_coverage_preserves_a_continuous_path(self):
        from experiments.archive.vowel_coverage import minimum

        first = dict(phones=["b","a"],track=1,source_start=0,source_stop=100)
        second = dict(phones=["a","t"],track=2,source_start=100,source_stop=200)
        choices = {("b","a"):[first],("a","t"):[second]}
        self.assertEqual(minimum("bat",choices),1)
        choices["a","t"].append(dict(second,track=1))
        self.assertEqual(minimum("bat",choices),0)
        choices["a","t"].pop()
        choices["b","a","t"] = [dict(first,phones=list("bat"))]
        self.assertEqual(minimum("bat",choices),0)

    def test_loop_exit_uses_actual_repeat_at_the_gate(self):
        from experiments.archive.expressive_midi import Expression

        engine = Expression.__new__(Expression)
        engine.analysis_pcm = lambda file:np.arange(2000)
        engine.analyse_flank = lambda samples,at:np.array([samples[-1],0])
        engine.flank = lambda unit,entering:np.zeros(2)
        unit = dict(file="a",loop=(500,900),start=200)
        self.assertEqual(engine.exit_gap(unit,{},600),799/2)
        self.assertEqual(engine.exit_gap(unit,{},800),599/2)

    def test_flank_cost_protects_connected_takes(self):
        from experiments.archive.expressive_midi import Expression

        engine = Expression.__new__(Expression)
        engine.model = dict(flank_weight=.75)
        engine.gap = lambda left,right:8.5
        left = dict(phones=["d","a"],track=1,source_stop=1000)
        right = dict(phones=["a","t"],track=1,source_start=1000)
        self.assertEqual(engine.flank_cost(left,right),0.)
        self.assertEqual(engine.flank_cost(left,dict(right,track=2)),3.)

    def test_stop_closure_moves_later_notes_only_at_short_quiet_joins(self):
        from unittest.mock import patch
        from experiments.archive.stop_closure import separate
        from experiments.archive.bank import RATE

        width = round(.002*RATE)
        for level,frames,track,expected in [(100,2,2,529),(100,10,2,0),(900,2,2,0),(100,2,1,0)]:
            left = dict(at=0,stop=1000,phones=["a","t"],source_join=(1,0,1000))
            right = dict(at=900,centre=100,phones=["t","i"],source_join=(track,1000,2000))
            last = dict(at=2000,phones=["i","s"])
            score = dict(events=[left,right,last],advance=3000,frames=4000)
            n = frames*width
            with patch('experiments.archive.speech.event_pcm',side_effect=[
                    [900]*max(0,1000-n)+[level]*n,[900]*100+[level]*n+[900]*1000]):
                separate(score,None,12)
            self.assertEqual([event["at"] for event in score["events"]],[0,900+expected,2000+expected])
            self.assertEqual((score["advance"],score["frames"]),(3000+expected,4000+expected))

    def test_interior_share_preserves_duration_and_clause_end(self):
        from experiments.archive.expressive_midi import Expression
        from experiments.archive.phrase_pitch import CENTER_HZ

        engine = Expression.__new__(Expression)
        engine.bend_range = 3
        engine.model = {"interior_ms":40,"interior_consonants":1}
        durations = [17,4410,4410,4410,4410,20]
        words = [(1,3,"water"),(4,4,"now")]
        targets = [(w,CENTER_HZ) for _,_,w in words]
        phones = ["#","ɒː","t","ə","n","#"]
        result = engine.source_lengths(durations,words,targets,phones)
        self.assertEqual(result,[17,4410,5292,5292,4410,20])
        with self.assertRaises(ValueError):
            engine.source_lengths(durations,words,targets,phones[:-1])

    def test_compare_phone_durations_requires_common_pronunciation(self):
        from experiments.archive.measure_phone_duration import compare

        ref = [("t",60),("ə",50)]
        first = {1:(ref,[("t",50),("ə",60)]),2:(ref,ref)}
        second = {1:(ref,ref),2:(ref,[("t",80)])}
        count,groups = compare([first,second])
        self.assertEqual(count,1)
        self.assertEqual(groups["consonant"],[[-10,0]])
        self.assertEqual(groups["schwa"],[[10,0]])

    def test_lift_keeps_low_words_and_caps_short_words(self):
        from experiments.archive.expressive_midi import Expression
        from experiments.archive.phrase_pitch import CENTER_HZ

        engine = Expression.__new__(Expression)
        engine.bend_range = 3
        engine.model = {"high_word_ms":40,"bend_timing":.5}
        words = [(1,1,"a"),(2,2,"day")]
        targets = [("a",CENTER_HZ*2),("day",CENTER_HZ/2)]
        result = engine.source_lengths([15,1000,4000,15],words,targets)
        self.assertEqual(result,[15,round(1000*(.7+.5*increment(3)/PHASE_ONE)),4000,15])

    def test_report_groups_by_text_prediction(self):
        from experiments.archive.measure_word_pace import register_report

        rows = [dict(case="one",word=w,index=i,duration_difference_ms=d)
                for i,(w,d) in enumerate([("a",-20),("day",10)])]
        report = register_report({"one":"a day."},{"worda":100},rows)
        self.assertEqual(report["above_centre"]["bias_ms"],-20)
        self.assertEqual(report["at_or_below_centre"]["bias_ms"],10)

    def test_passage_drift_excludes_unmatched_gaps(self):
        from experiments.archive.measure_word_pace import passage_timing

        first = dict(gap_difference_ms="",duration_difference_ms=10,onset_difference_ms=0)
        last = dict(first,reference_gap_ms=140,generated_gap_ms=20,gap_difference_ms=-120,
                    onset_difference_ms=-110)
        result = passage_timing([first,last])
        self.assertEqual(result["adjacent"],1)
        self.assertEqual(result["missed_long_gaps"],1)
        self.assertEqual(result["total_word_delta_ms"],20)
        self.assertEqual(result["total_gap_delta_ms"],-120)
        self.assertEqual(result["median_abs_onset_ms"],55)

    def test_wheel_delta_integrates_across_bends(self):
        from experiments.archive.intonation import wheel_phase
        from experiments.archive.measure_word_pace import wheel_delta

        score = dict(frames=RATE,wheel=[(RATE//4,4096),(RATE//2,0)],bend_range=2)
        phase = wheel_phase(score)
        self.assertEqual(wheel_delta(phase,0,.25),0)
        self.assertAlmostEqual(wheel_delta(phase,.1,.7),250*(1-increment(1)/PHASE_ONE))
        with self.assertRaises(ValueError):
            wheel_delta(phase,-.01,.7)


class WordPace(unittest.TestCase):
    def test_phrase_form_requires_evidence_in_both_positions(self):
        from collections import Counter
        from experiments.archive.phrase_forms import select

        full,weak = tuple("and"),tuple("ənd")
        bank = {"observed_pronunciations":{"and":full}}
        groups = {"and":(Counter({weak:60,full:40}),Counter({weak:10,full:30}))}
        self.assertEqual(select(groups,bank),{"and":{"inside":weak}})
        groups["and"][1][full] -= 1
        self.assertEqual(select(groups,bank),{})
        groups["and"][1][full] += 1
        bank["context_pronunciations"] = {"and":{"vowel":full}}
        self.assertEqual(select(groups,bank),{})

    def test_phrase_form_training_excludes_reserved_chapters(self):
        from experiments.archive.book_cases import audit_bank

        for tracks in ([],[1,13]):
            model = {"phrase_forms":{"tracks":tracks,"forms":{"and":{}}}}
            with self.assertRaisesRegex(ValueError,"phrase form tracks"):
                audit_bank(Path("."),dict(units=[],phrase_model=model),{13})

    def test_pace_training_provenance(self):
        from experiments.archive.book_cases import audit_bank

        data = dict(units=[],phrase_model={"word_pace":[1]})
        with self.assertRaisesRegex(ValueError,"Missing word pace"):
            audit_bank(Path("."),data,{13})
        data["phrase_model"]["pace_tracks"] = [1,13]
        with self.assertRaisesRegex(ValueError,"Word pace includes"):
            audit_bank(Path("."),data,{13})

    def test_report_separates_plan_and_render(self):
        from experiments.archive.measure_word_pace import duration_groups, errors, summarize

        plans = {"a":[("she",180,True)]}
        row = dict(case="a",index="0",word="she",original_start=".10",original_end=".30",
                   generated_start=".50",generated_end=".71")
        result = summarize(list(errors([row],plans)))
        self.assertEqual(duration_groups([row],plans),{"final":result["all"]})
        plans2 = {"a":[("she",180,False),("said",200,False),("nothing",500,False)]}
        rows = [dict(row,index=str(i),word=w) for i,(w,_,_) in enumerate(plans2["a"])]
        self.assertEqual(set(duration_groups(rows,plans2)),{"short","medium","long"})
        self.assertEqual(result["all"]["plan_minus_reference"]["bias_ms"],-20)
        self.assertEqual(result["final"]["render_minus_plan"]["bias_ms"],30)
        self.assertEqual(result["all"]["render_minus_reference"]["bias_ms"],10)
        with self.assertRaises(ValueError):
            list(errors([dict(row,word="he")],plans))


    def test_timing_profile_depends_on_position(self):
        from experiments.archive.word_pace import features

        args = (["a","b","cat"],2,["k","a","t"],".",[1500,3500,1400])
        profile = [180,200,20]
        generic = features({"cat":{"any":profile}},*args)
        start = features({"cat":{"any":profile,"start":profile}},*args)
        end = features({"cat":{"any":profile,"end":profile}},*args)
        self.assertEqual(generic,start)
        self.assertNotEqual(start,end)

    def test_millisecond_correction_is_bounded(self):
        from experiments.archive.word_pace import adjust, features

        args = ({},["new"],0,["n","ʉː"],".",[1470,2940])
        weights = [0]*len(features(*args))
        self.assertEqual(adjust(weights,*args),args[-1])
        for change,scale in ((100,1.1),(500,1.24),(-500,.76)):
            weights[0] = change
            self.assertEqual(adjust(weights,*args),[round(d*scale) for d in args[-1]])
        with self.assertRaises(ValueError):
            adjust(weights[:-1],*args)

    def test_fit_limits_effect_of_outliers(self):
        from experiments.archive.word_pace import fit

        rows = [([1],20)]*500+[([1],-500)]*5
        self.assertTrue(180<=fit(rows)[0]<=200)


class WordRhythm(unittest.TestCase):
    def test_initial_timing_is_optional(self):
        from experiments.archive.word_rhythm import adjust

        clause = (["a"],0,["ə"],".")
        short,long = [round(.06*RATE)],[round(.15*RATE)]
        model = {"p6":100}
        self.assertEqual(adjust(model,*clause,short),short)
        model["timing_v2"] = 1
        self.assertGreater(adjust(model,*clause,short)[0],short[0])
        self.assertEqual(adjust(model,*clause,long),long)


class TransitionSpectrum(unittest.TestCase):
    def test_shared_endpoint_and_silence(self):
        from experiments.archive.transition_spectrum import STEPS, trajectory

        targets = {"a|b":np.ones((STEPS,2)), "b|a":np.full((STEPS,2),3.)}
        times,values,weights = trajectory(["a","b","a","#"],[0,20,60,80],targets)
        self.assertEqual(len(times),3*(STEPS-1)+1)
        self.assertEqual(times[STEPS-1],20)
        np.testing.assert_array_equal(values[STEPS-1],[2.,2.])
        self.assertEqual(weights[STEPS-1],1)
        self.assertEqual(weights[-1],0)

    def test_loop_and_cut_preservation(self):
        from experiments.archive.transition_spectrum import STEPS, prepare
        from experiments.archive.phone_envelope import FILTERS

        pcm = np.zeros(2400)
        pcm[100:-100] = np.rint(8000*np.sin(np.linspace(.01,19*np.pi-.01,2200)))
        unit = dict(phones=["a","b"],start=300,stop=2100,file="sample")
        targets = {"a|b":np.zeros((STEPS,len(FILTERS)+1))}
        output = prepare(pcm,unit,targets)
        self.assertEqual(len(output),len(pcm))
        np.testing.assert_array_equal(output[:105],pcm[:105])
        np.testing.assert_array_equal(output[-105:],pcm[-105:])
        np.testing.assert_array_equal(prepare(pcm,dict(unit,loop=[500,730]),targets),pcm)


class PhraseRegister(unittest.TestCase):
    def test_other_book_transposition(self):
        from experiments.archive.phrase_pitch import fit_register

        def book(offset):
            return [(("bias",position),pitch+offset)
                    for position,pitch in (("early",85),("late",-45)) for _ in range(60)]

        target = book(0)
        for count in (0,2):
            original = fit_register({0:target,1:book(0)},0,count)
            shifted = fit_register({0:target,1:book(-125)},0,count)
            self.assertEqual(original,shifted)
            self.assertGreater(shifted["early"],shifted["late"])
        with self.assertRaisesRegex(ValueError,"reference book"):
            fit_register({1:target},0)


class SamplePlayback(unittest.TestCase):
    def setUp(self):
        self.units = [dict(key=k, velocity=97, file=str(k), frames=512) for k in (60,61)]
        self.bank = dict(units=self.units, bend_range=2)

    def test_attack_guard_tracks_bend_range(self):
        from experiments.archive.sample_onsets import BEND_RANGES, center_onsets

        for span in BEND_RANGES:
            for value in (-8192,8191):
                bends = np.full(30,value)
                center_onsets(bends,176,[{"at":1760}],96,span)
                self.assertEqual(bends[0],value)
                self.assertAlmostEqual(abs(bends[10])*span/8192,.45,places=3)
                for key in range(8,128):
                    self.assertEqual(catalogue_key(key,int(bends[10]),96,span),key)
        self.assertEqual(catalogue_key(60,1024,96,4),61)
        self.assertEqual(catalogue_key(60,1024,96,2),60)

    def test_selection(self):
        for key in range(128):
            self.assertEqual(catalogue_key(key,0),key)
            self.assertEqual(catalogue_key(key,-1),max(0,key-1))
            self.assertEqual(catalogue_key(key,4096),min(127,key+1))
        messages = [(0,(WHEEL,127,63)), (0,(ON,60,97)), (100,(OFF,60,0))]
        with self.assertRaisesRegex(ValueError,"another sample"):
            play_notes(messages,self.bank)
        with self.assertRaisesRegex(ValueError,"tuned"):
            play_notes(messages,dict(units=self.units))

    def test_overlap_round_trip(self):
        score = {"frames":1000, "messages":[
            (1,[ON,60,97]), (91,[WHEEL,0,32]), (239,[WHEEL,0,64]),
            (239,[ON,61,97]), (333,[WHEEL,0,96]), (514,[OFF,60,0]),
            (691,[WHEEL,0,64]), (789,[OFF,61,0])]}
        expected = play_notes(note_messages(score),self.bank)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"overlap.mid"
            to_midi(score,path)
            self.assertEqual(performance(path,self.bank,PRELUDE),expected)
        self.assertEqual([e["at"] for e in expected["events"]],[1,239])
        signal = np.arange(512,dtype=np.int16)*12
        mix = mix_bent(expected,lambda _:signal)
        self.assertEqual(mix[0],0)
        self.assertTrue(np.any(mix[240:510]))
        self.assertFalse(np.any(mix[789:]))

    def test_breath_round_trip(self):
        cc = 0xb0 | CHANNEL
        score = {"frames":700, "messages":[(0,[cc,2,80]), (0,[ON,60,97]),
                 (51,[ON,61,97]), (100,[cc,2,40]), (512,[OFF,60,0]),
                 (563,[OFF,61,0]), (570,[cc,2,80])]}
        direct = play_notes(note_messages(score),self.bank)
        with TemporaryDirectory() as temp:
            path = Path(temp)/'experiments.archive.breath.mid'
            to_midi(score,path)
            self.assertEqual(performance(path,self.bank,PRELUDE),direct)
        dry = dict(direct,breath=[])
        pcm = np.full(512,5000,dtype=np.int16)
        plain = mix_bent(dry,lambda _:pcm)
        result = mix_bent(direct,lambda _:pcm)
        np.testing.assert_array_equal(plain[:100],result[:100])
        np.testing.assert_allclose(result[350:480],plain[350:480]/2,atol=1)
        self.assertLess(max(abs(np.diff(result[99:350]))),30)
        with self.assertRaisesRegex(ValueError,"breath control"):
            play_notes([(0,(cc,1,50))],self.bank)

    def test_harmonic_motion_detects_overtone_phase_change(self):
        from experiments.archive.join_phase import harmonic_motion

        lag = 50
        t = np.arange(6*lag)/lag
        wave = 3000*np.sin(2*np.pi*t)
        steady = wave+600*np.sin(6*np.pi*t)
        jump = wave+600*np.sin(6*np.pi*t+(t>=3)*1.8)
        costs = harmonic_motion(np.stack([steady,jump,steady/2,np.zeros_like(t)]),lag)
        self.assertTrue(np.isfinite(costs).all())
        self.assertLess(costs[0],costs[1])
        self.assertAlmostEqual(costs[0],costs[2],places=6)

    def test_join_pitch_motion(self):
        from experiments.archive.join_phase import period_motion

        lag = 50
        t = np.arange(6*lag)/lag
        stable = np.sin(2*np.pi*t)
        chirp = np.sin(2*np.pi*(t+.05*(t-3)**2))
        costs = period_motion(np.stack([stable,chirp,np.zeros_like(t)]),lag)
        self.assertTrue(np.all(np.isfinite(costs)))
        self.assertLess(costs[0],min(costs[1:]))

    def test_phase_alignment(self):
        for left in (1,2):
            for right in (1,2):
                with self.subTest(left=left,right=right):
                    self.check_alignment(left,right)

    def check_alignment(self,left_stride,right_stride):
        from types import SimpleNamespace
        from experiments.archive.bank import write_sample
        from experiments.archive.join_phase import align, RADIUS
        from experiments.archive.measure_periods import probe

        pitch = RATE/200
        frames = 4200
        t = np.arange(frames)
        left = np.sin(t*2*np.pi/200)*np.clip((4000-t)/400,0,1)
        right = np.sin((t+60)*2*np.pi/200)*np.clip(t/400,0,1)
        units = {str(k):dict(file=str(k),key=k,velocity=97,frames=frames) for k in (60,61)}
        notes = [dict(key=60,phones=["m","a"],source_join=(1,0,3800),stop=3800,pitch_end=pitch),
                 dict(key=61,phones=["a","n"],source_join=(2,200,4000),centre=200,pitch_start=pitch)]
        messages = [(0,[ON,60,97]),(3600,[ON,61,97]),(4400,[OFF,60,0]),(8000,[OFF,61,0])]
        score = dict(events=notes,messages=messages.copy())
        pcm = {str(i):np.rint(x*12000).astype("<i2") for i,x in enumerate([left,right],60)}
        for key,stride in zip(("60","61"),(left_stride,right_stride)):
            units[key]["storage_rate"] = RATE//stride
            pcm[key] = pcm[key][::stride]
        bank = dict(units=list(units.values()),bend_range=2)
        with TemporaryDirectory() as temp:
            for name,x in pcm.items():
                write_sample(Path(temp)/name,x.tobytes(),rate=units[name]["storage_rate"])
            engine = SimpleNamespace(directory=Path(temp),units=units,detune=64,bend_range=2,model={"phase_balance":2,"mixed_phase":True})
            align(score,engine,45)
        updated = score["messages"]
        self.assertEqual(updated[2:],messages[2:])
        self.assertLessEqual(abs(updated[1][0]-3600),RADIUS)
        before,after = [mix_bent(play_notes(events,bank),pcm.__getitem__) for events in (messages,updated)]
        self.assertGreater(probe(after,3800)[0],probe(before,3800)[0])

    def test_simulated_cc_slots_keep_original_order_and_priority(self):
        from experiments.archive.measure_wire import controller_load

        start = round(PRELUDE*1000)
        events = [(start,ON,60,100),(start+40,OFF,60,0)]
        for stagger,times in [(False,[0,0,20,20]),(True,[0,10,20,30])]:
            result = controller_load(events,500,2,50,stagger)
            self.assertEqual([e for e in result if e[1] is not None],events)
            self.assertEqual(result[0],events[0])
            self.assertEqual([e[0]-start for e in result if e[1] is None],times)
        with self.assertRaises(ValueError):
            controller_load(events,500,2,0,True)

    def test_serial_transmission_preserves_order_and_catches_up(self):
        from experiments.archive.measure_wire import queued
        from experiments.archive.speech import TIMING_PPQ

        at = round(PRELUDE*RATE)
        events = [(at,WHEEL,0,64),(at,ON,60,100),(at,ON,64,98),(at+441,OFF,60,0)]
        messages = list(queued(events,TIMING_PPQ))
        self.assertEqual([m for _,m,_ in messages],[e[1:] for e in events])
        self.assertEqual([t for t,_,_ in messages],[0,42,85,441])
        np.testing.assert_allclose([ms for _,_,ms in messages],[0,.96,1.92,0])

    def test_long_vowel_glide_preserves_the_centre_and_short_shapes(self):
        from experiments.archive.vowel_pitch import extend_glide

        shape = [40., 10., -60.]
        self.assertEqual(extend_glide(shape, .080, 1.), shape)
        self.assertEqual(extend_glide(shape, .125, 1., 130), shape)
        self.assertEqual(extend_glide(shape, .200, 1., 130), [110., 10., -90.])
        self.assertEqual(extend_glide(shape, .150, 1.), [110., 10., -90.])
        self.assertEqual(extend_glide(shape[::-1], .150, 1.), [-90., 10., 110.])

    def test_pitch_scales_reject_unvoiced_intervals_in_either_render(self):
        from experiments.archive.measure_pitch_scales import motion

        data = np.tile(np.arange(21, dtype=float), (3, 2, 1))
        data[0, 0, 8] = np.nan
        data[1, 1, 12] += 250
        movement, curvature = motion(data, 5)
        np.testing.assert_array_equal(movement, [[10, 10]])
        np.testing.assert_array_equal(curvature, [[0, 0]])

    def test_glide_stops_at_pitch_breaks_and_keeps_wheel_bounds(self):
        from experiments.archive.pitch_feedback import glide_steps, smooth_turns

        pitch = np.r_[np.arange(30)*4., np.nan, 400.-3*np.arange(30)]
        active = abs(np.diff(pitch)) < 180
        slopes = glide_steps(pitch, active, 1.5)
        np.testing.assert_allclose(slopes[[13, 29, 30, 44]], [6, 0, 0, -4.5])
        desired = np.where(np.arange(len(pitch))%2, -60., 60.)
        limits = np.full((2, len(pitch)), 300.)
        limits[0] *= -1
        limits[:, [15, 45, -1]] = 0.
        fitted = smooth_turns(pitch, desired, desired, limits, 10, 1, 1.5, 7)
        self.assertTrue(np.all(np.isfinite(fitted)))
        self.assertTrue(np.all((limits[0] <= fitted) & (fitted <= limits[1])))
        self.assertLess(np.linalg.norm(np.diff(fitted)), np.linalg.norm(np.diff(desired)))
        for invalid in (-1., float("nan")):
            with self.assertRaises(ValueError):
                glide_steps(pitch, active, invalid)
            with self.assertRaises(ValueError):
                smooth_turns(pitch, desired, desired, limits, 10, 1, 1, invalid)

    def test_turn_smoothing_preserves_linear_pitch_and_guards(self):
        from experiments.archive.pitch_feedback import smooth_turns
        from experiments.archive.expressive_midi import HOP
        from experiments.archive.sample_onsets import guard_limits
        from scipy.ndimage import gaussian_filter1d

        t = np.arange(71)
        pitch = 4.*t-140.
        zero = np.zeros_like(pitch)
        limits = guard_limits(len(t),HOP,[{"at":35*HOP}],64,3)*300/8192
        np.testing.assert_array_equal(smooth_turns(pitch,zero,zero,limits,60),zero)
        pitch[20:24] = np.nan
        pitch[24:] -= 170.
        np.testing.assert_array_equal(smooth_turns(pitch,zero,zero,limits,60),zero)
        bump = 140*np.exp(-.5*((t-35)/2.3)**2)
        fitted = smooth_turns(bump,zero,zero,limits,60)
        self.assertTrue(np.all(fitted[33:37]==0))
        self.assertEqual(fitted[-1],0)
        response = gaussian_filter1d(.5*(np.r_[0.,fitted]+np.r_[fitted,0.]),1.25,mode="constant")[:-1]
        self.assertLess(np.linalg.norm(np.diff(bump+response,2)),np.linalg.norm(np.diff(bump,2)))
        for invalid in (0.,-1.,float("nan")):
            with self.assertRaises(ValueError):
                smooth_turns(bump,zero,zero,limits,invalid)

    def test_acoustic_smoothing_preserves_onsets_and_unvoiced_silence(self):
        from experiments.archive.expressive_midi import HOP
        from experiments.archive.pitch_feedback import smooth_voice
        from experiments.archive.sample_onsets import guard_limits
        from scipy.ndimage import gaussian_filter1d

        t = np.arange(75)
        pitch = 120*np.exp(-.5*((t-36)/2.5)**2)
        zero = np.zeros(len(t))
        limits = guard_limits(len(t),HOP,[{"at":36*HOP}],64,3)*300/8192
        fitted = smooth_voice(pitch,zero,zero,limits,8)
        self.assertTrue(np.all(fitted[34:38]==0))
        self.assertEqual(fitted[-1],0)
        response = gaussian_filter1d(fitted,1.25,mode="constant")
        estimate = pitch+.5*(response+np.r_[0.,response[:-1]])
        self.assertLess(np.linalg.norm(np.diff(estimate)),np.linalg.norm(np.diff(pitch)))
        missing = np.full(len(t),np.nan)
        np.testing.assert_array_equal(smooth_voice(missing,zero,zero,limits,8),zero)
        with self.assertRaises(ValueError):
            smooth_voice(pitch,zero,zero,limits,-1)

    def test_turn_damping_limits_controller_reversals(self):
        from experiments.archive.pitch_feedback import smooth_turns

        zero = np.zeros(61)
        limits = np.array([zero-300,zero+300])
        limits[:,-1] = 0
        desired = np.where(np.arange(61)%2,80.,-80.)
        desired[-1] = 0.
        base = smooth_turns(zero,zero,desired,limits,10)
        damped = smooth_turns(zero,zero,desired,limits,10,4)
        self.assertLess(np.linalg.norm(np.diff(damped)),.2*np.linalg.norm(np.diff(base)))
        self.assertEqual(damped[-1],0)
        with self.assertRaises(ValueError):
            smooth_turns(zero,zero,desired,limits,10,-1)

    def test_wheel_slew_preserves_guards_and_linear_glides(self):
        from experiments.archive.sample_onsets import center_onsets, limit_wheel, GUARD_FRAMES
        from experiments.archive.expressive_midi import HOP

        for span in (2,3,4):
            for detune in (64,96):
                bends = np.random.default_rng(9).integers(-8192,8192,250)
                events = [{"at":i*HOP+71} for i in (10,14,102,240)]
                center_onsets(bends,HOP,events,detune,span)
                bends[-1] = 0
                before = bends.copy()
                limit_wheel(bends,HOP,span,5)
                self.assertTrue(np.all(abs(bends)<=abs(before)))
                self.assertLessEqual(abs(np.diff(bends)).max()*span*100/8192,5*HOP*1000/RATE)
                self.assertEqual(bends[-1],0)
                for event in events:
                    for t in range(event["at"]-GUARD_FRAMES,event["at"]+GUARD_FRAMES+1):
                        self.assertEqual(catalogue_key(60,int(bends[t//HOP]),detune,span),60)
        line = np.arange(-2000,2000,200)
        copy = line.copy()
        limit_wheel(copy,HOP,3,5)
        np.testing.assert_array_equal(copy,line)
        for invalid in (-1,0,float("inf"),float("nan"),.0001):
            with self.assertRaises(ValueError):
                limit_wheel(copy,HOP,3,invalid)

    def test_onset_glide_keeps_sample_selection(self):
        from experiments.archive.sample_onsets import center_onsets, GUARD_FRAMES
        hop = round(.004*RATE)
        events = [dict(at=hop*k) for k in (5,9,22)]
        for sign in (-1,1):
            original = np.full(26,sign*6400)
            glide = original.copy()
            center_onsets(original,hop,events,96,3)
            center_onsets(glide,hop,events,96,3,6)
            self.assertLess(max(abs(np.diff(glide))),max(abs(np.diff(original))))
            for event in events:
                start = (event["at"]-GUARD_FRAMES)//hop
                stop = (event["at"]+GUARD_FRAMES)//hop+1
                for value in glide[start:stop]:
                    self.assertEqual(catalogue_key(60,int(value),96,3),60)

    def test_half_semitone_zone(self):
        from experiments.archive.sample_onsets import center_onsets
        from experiments.archive.intonation import header_pitch

        for key in range(8,128):
            self.assertEqual(header_pitch(key,RATE,96)-header_pitch(key,RATE),32768)
            for wheel in (-2048,0,2047):
                self.assertEqual(catalogue_key(key,wheel,96),key)
        self.assertEqual(catalogue_key(60,-2049,96),59)
        self.assertEqual(catalogue_key(60,2048,96),61)
        with self.assertRaises(ValueError):
            header_pitch(116,RATE//2,96)
        bends = np.array([-7000,-1045,0,800,6000])
        center_onsets(bends,100,[dict(at=200)],96)
        np.testing.assert_array_equal(bends,[-1843,-1045,0,800,1843])
        messages = [(0,(WHEEL,0,56)),(0,(ON,60,97)),(400,(OFF,60,0))]
        self.assertEqual(play_notes(messages,dict(self.bank,osc_detune=96))["events"][0]["file"],"60")

    def test_pitch_shape_spans_nucleus(self):
        from experiments.archive.vowel_pitch import shape_events

        phones = ["#","a","#"]
        regions = [(dict(start=0,stop=4000,phones=phones[:2]),False),
                   (dict(start=0,stop=5000,nucleus=True,phones=["a","a"]),False),
                   (dict(start=0,stop=4000,phones=phones[1:]),False)]
        result = shape_events(regions,phones,[1000,3000,1000],[(1,1,"a")],{"esL":[110,0,-95]})
        curves = [u["pitch_shape"][1] for u,_ in result]
        self.assertEqual(curves[0][-1],curves[1][0])
        self.assertEqual(curves[1][-1],curves[2][0])
        self.assertGreater(curves[1][0],0)
        self.assertLess(curves[1][-1],0)
        self.assertNotIn("pitch_shape",regions[0][0])

    def test_rhythm_uses_position_and_punctuation(self):
        from experiments.archive.word_rhythm import adjust

        phones = ["m","a","n"]
        words = ["this","man"]
        model = {"end0.":200,"wman":50}
        lengths = [100,200,100]
        self.assertEqual(adjust(model,words,0,phones,".",lengths),lengths)
        self.assertEqual(adjust(model,words,1,phones,".",lengths),[128,257,128])
        self.assertEqual(adjust(model,words,1,phones,",",lengths),[105,210,105])

    def test_open_short_vowel(self):
        from experiments.archive.expressive_midi import Expression

        def unit(key,phones):
            return dict(file=str(key),phones=list(phones),key=key,start=0,stop=3000,
                        level_start=-20,level_end=-20,pitch_start=200,pitch_end=200,
                        band_start=[],band_end=[])
        whole,left,right = unit(1,"man"),unit(2,"ma"),unit(3,"an")
        vowel = dict(unit(4,"aa"),nucleus=True)
        sequence = [(whole,False)]
        data = dict(units=[whole,left,right,vowel],bend_range=2,phrase_model={})
        expression = Expression(data,None)
        expression.gap = lambda a,b:0
        lengths = [3000,8200,3000]
        self.assertEqual(expression.open_vowels(sequence,lengths,65),[(left,False),(right,False)])
        self.assertEqual(expression.open_vowels(sequence,[1500,2000,1500],65),sequence)
        right["pitch_start"] = 0
        self.assertEqual(expression.open_vowels(sequence,lengths,65),sequence)

    def test_recut(self):
        from experiments.archive.bank import sample_bytes
        from experiments.archive.mixed_rate import pack

        pcm = np.rint(4500*np.sin(2*np.pi*np.arange(4096)/80)).astype("<i2")
        unit = dict(frames=len(pcm),start=320,stop=3750,key=60,anchors=[1000])
        item,data = pack(unit,pcm)
        self.assertEqual(item["frames"],2*len(data))
        self.assertEqual(item["stop"]-item["start"],3430)
        self.assertEqual(item["anchors"],unit["anchors"])
        self.assertEqual(item["storage_bytes"],sample_bytes(len(data)))
        self.assertEqual((data[0],data[-1]),(0,0))
        self.assertGreater(data[1],0)
        self.assertGreater(data[-2],0)
        self.assertIsNone(pack(dict(unit,key=117),pcm))
        self.assertIsNone(pack(dict(unit,loop=[340,850]),pcm))
        self.assertIsNone(pack(item,data))

    def test_mixed_rates(self):
        from experiments.archive.bank import write_sample
        from experiments.archive.speech import pcm_file
        from experiments.archive.intonation import header_pitch, interpolate

        self.assertEqual(increment(0,RATE//2),PHASE_ONE//2)
        self.assertEqual(header_pitch(116,RATE//2),0x7fffdc)
        with self.assertRaises(ValueError):
            header_pitch(117,RATE//2)
        with self.assertRaises(ValueError):
            header_pitch(60,32000)
        pcm = np.arange(256,dtype="<i2")*64
        units = [dict(self.units[0],storage_rate=RATE//2),self.units[1]]
        bank = dict(self.bank,units=units)
        score = {"frames":800,"messages":[(0,[ON,60,97]),(0,[ON,61,97]),
                 (128,[WHEEL,0,32]),(512,[OFF,60,0]),(512,[OFF,61,0])]}
        with TemporaryDirectory() as temp:
            base = Path(temp)
            write_sample(base/"60.wav",pcm.tobytes(),60,RATE//2)
            self.assertEqual(len(pcm_file(base,"60.wav")),512)
            self.assertEqual(len(pcm_file(base,"60.wav",raw=True)),256)
            with self.assertRaises(ValueError):
                pcm_file(base,"60.wav",expected_rate=RATE)
            to_midi(score,base/"rate.mid")
            replay = performance(base/"rate.mid",bank,PRELUDE)
        full = np.arange(512,dtype=np.int16)*8
        result = mix_bent(replay,lambda f:pcm if f=="60" else full)
        expected = np.zeros(512,dtype=np.int32)
        for rate,data in [(RATE,full),(RATE//2,pcm)]:
            at = np.arange(512)
            phase = np.minimum(at,128)*increment(0,rate)+np.maximum(at-128,0)*increment(-1,rate)
            expected += interpolate(data,phase)
        np.testing.assert_array_equal(result[:512],expected)

    def test_loop_blend_preserves_recorded_return_at_all_phases(self):
        from experiments.archive.intonation import interpolate
        from experiments.archive.loop_blend import blend
        from experiments.archive.vowel_loop import extend

        a,b = 370,931
        x = np.arange(1024,dtype=np.int16)-a+1
        x[b-120:] = 50*(np.arange(1024-b+120)-119)
        y = blend(x,[a,b])
        self.assertEqual(len(x),len(y))
        np.testing.assert_array_equal(y[:b-67],x[:b-67])
        np.testing.assert_array_equal(y[b:],x[b:])
        phases = np.arange(-3*PHASE_ONE,3*PHASE_ONE,PHASE_ONE//256)
        expected = interpolate(x,a*PHASE_ONE+phases)
        for k in range(3):
            actual = interpolate(extend(y,[a,b],2400),(b+k*(b-a))*PHASE_ONE+phases)
            np.testing.assert_array_equal(actual,expected)
        with self.assertRaises(ValueError):
            blend(x,[a+1,b])

    def test_return_markers_follow_pitch_bends(self):
        from experiments.archive.measure_returns import markers

        event = dict(file="u",at=120,gate=1600,frames=2100,loop=[370,931])
        score = dict(wheel=[(400,4096)],frames=2300,events=[event],bend_range=2)
        actual = list(markers(score,{"u":dict(frames=1024)}))
        phase = 0
        expected = []
        for t in range(120,2220):
            if phase>=(931+len(expected)*561)*PHASE_ONE:
                expected.append(t)
            phase += increment(0 if t<400 else 1)
        self.assertEqual([t for t,k,_ in actual if k=="loop"],expected)
        self.assertIn((1720,"gate","u"),actual)

    def test_loop_fields_and_release(self):
        from experiments.archive.vowel_loop import extend, loop_fields, release

        loop = [370,931]
        packed,restart,end = loop_fields(*loop,1024)
        self.assertEqual(packed&512,512)
        self.assertEqual(228+(restart-1)*264+(packed>>15),loop[0])
        self.assertEqual(228+(end-1)*264+(packed&511),loop[1])
        for bad in ([200,931],[370,399],[370,1025],[370,756]):
            with self.assertRaises(ValueError):
                loop_fields(*bad,1024)
        signal = np.arange(1024,dtype=np.int16)*10
        wrapped = extend(signal,loop,1800)
        np.testing.assert_array_equal(wrapped[:931],signal[:931])
        np.testing.assert_array_equal(wrapped[931:1492],signal[370:931])
        bank = dict(self.bank,units=[dict(self.units[0],frames=1024,loop=loop)])
        score = dict(frames=2200,events=[dict(key=60,velocity=97,at=0,frames=1024,gate=1800)])
        with TemporaryDirectory() as temp:
            midi = Path(temp)/"held.mid"
            to_midi(score,midi)
            decoded = performance(midi,bank,PRELUDE)
        self.assertEqual(decoded["events"][0]["gate"],1800)
        output = mix_bent(decoded,lambda _:signal)
        np.testing.assert_array_equal(output[:1800],tuned_pcm(extend(signal,loop,1810),PHASE_ONE)[:1800])
        self.assertGreater(output[1801],0)
        self.assertFalse(np.any(output[1800+len(release()):]))
        self.assertTrue(np.all(np.diff(release())<=0))
        self.assertLess(release()[-1],1e-5)

    def test_adaptive_bandpass(self):
        from scipy.signal import lfilter
        from experiments.archive.phone_envelope import SIZE, WINDOW, spectrum
        from experiments.archive.speech_filter import best_balance, coefficients, vowel_profiles
        from experiments.archive.phone_timing import ALPHABET

        rng = np.random.default_rng(123)
        dry = rng.normal(0,2500,(3,SIZE))
        wet = lfilter(*coefficients(71,24),dry)
        target = np.array([0,16,36])
        mixed = dry+(wet-dry)*target[:,None]/128
        profiles = spectrum((np.fft.rfft(mixed*WINDOW)/(32768*SIZE/2)).T).T
        profiles -= profiles.mean(axis=1,keepdims=True)
        np.testing.assert_array_equal(best_balance(dry,wet,profiles,36),target)
        raw = np.r_[profiles[0],-40]
        packed = vowel_profiles({"a":raw,"a_VV":raw,"s":raw})
        self.assertEqual(list(packed),["a"])
        self.assertEqual(len(packed["a"]),28)
        restored = np.array([ALPHABET.index(c)-32 for c in packed["a"]])
        np.testing.assert_allclose(restored,profiles[0],atol=.5)

    def test_parallel_filter(self):
        from experiments.archive.speech_filter import coefficients
        from scipy.signal import freqz

        cc = 0xb0 | CHANNEL
        bank = dict(self.bank,parallel_bp12=[73,31])
        score = {"frames":700, "messages":[(0,[cc,53,0]), (0,[ON,60,97]),
                 (100,[cc,53,22]), (512,[OFF,60,0]), (513,[cc,53,0])]}
        expected = play_notes(note_messages(score),bank)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"filter.mid"
            to_midi(score,path)
            self.assertEqual(performance(path,bank,PRELUDE),expected)
            with self.assertRaisesRegex(ValueError,"parallel"):
                performance(path,self.bank,PRELUDE)
        signal = np.rint(4000*np.sin(2*np.pi*750*np.arange(512)/RATE))
        plain = mix_bent(dict(expected,balance=[]),lambda _:signal)
        result = mix_bent(expected,lambda _:signal)
        np.testing.assert_array_equal(plain[:100],result[:100])
        self.assertGreater(np.std(result[350:500]),np.std(plain[350:500]))
        freq,transfer = freqz(*coefficients(73,31),worN=4096,fs=RATE)
        peak = freq[np.argmax(abs(transfer))]
        self.assertTrue(700 < peak < 820)
        self.assertAlmostEqual(abs(transfer[0]),0)

    def test_swept_filter_state_and_midi(self):
        from experiments.archive.speech_filter import coefficients, swept_bandpass

        cc = 0xb0 | CHANNEL
        bank = dict(self.bank,parallel_bp12=[84,18])
        messages = [(0,[ON,60,97]), (0,[cc,53,16]), (1,[cc,80,76]),
                    (170,[cc,80,88]), (170,[cc,81,38]), (400,[cc,53,0]),
                    (512,[OFF,60,0]), (530,[cc,81,18]), (530,[cc,80,84])]
        score = dict(frames=600, messages=messages)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"sweep.mid"
            to_midi(score,path)
            played = performance(path,bank,PRELUDE)
            self.assertEqual(played,play_notes(note_messages(score),bank))
            with self.assertRaisesRegex(ValueError,"parallel"):
                performance(path,self.bank,PRELUDE)
        signal = np.random.default_rng(14).normal(size=700)
        expected = np.zeros_like(signal)
        for i in range(len(signal)):
            params = (84,18) if i==0 or i>=530 else (76,18) if i<170 else (88,38)
            b,a = coefficients(*params)
            expected[i] = b[0]*signal[i]
            if i:
                expected[i] -= a[1]*expected[i-1]
            if i>=2:
                expected[i] += b[2]*signal[i-2]-a[2]*expected[i-2]
        actual = swept_bandpass(signal,bank["parallel_bp12"],played["filter_changes"])
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_filter_path_returns_to_patch(self):
        from experiments.archive.filter_path import messages, held_messages
        from experiments.archive.phone_envelope import SIZE, FILTERS

        grid = np.arange(10)*441
        frames = np.tile(5000*np.sin(np.arange(SIZE)*.18),(8,1))
        target = np.zeros((8,len(FILTERS)))
        target[:,5] = 30
        initial = {53:0,80:84,81:18}
        state = initial.copy()
        events = list(messages(grid,np.arange(1,9),frames,target,32,(84,18)))
        self.assertTrue(any(cc==53 and value>0 for _,(_,cc,value) in events))
        for _,(_,cc,value) in events:
            self.assertIn(cc,initial)
            self.assertTrue(0<=value<=127)
            state[cc] = value
        self.assertEqual(state,initial)
        wet_until = 0
        held = list(held_messages(grid,np.arange(1,9),frames,target,32,(84,18)))
        self.assertTrue(any(cc==53 and value>0 for _,(_,cc,value) in held))
        for t,(_,cc,value) in held:
            if cc in (80,81):
                self.assertEqual(state[53],0)
                self.assertGreaterEqual(t,wet_until)
            elif not value:
                wet_until = t + 3*441
            state[cc] = value
        self.assertEqual(state,initial)

    def test_pause_uses_last_held_note(self):
        from experiments.archive.book_cases import midi_pauses

        score = {"frames":5000, "events":[{}, {}, {}],
                 "clauses":[{"first_event":2,"words":["again"],"before":","}],
                 "messages":[(0,[ON,60,97]), (100,[ON,61,97]), (300,[OFF,60,0]),
                             (500,[OFF,61,0]), (700,[WHEEL,1,64]), (800,[WHEEL,0,64]),
                             (4910,[ON,60,97]), (4990,[OFF,60,0])]}
        with TemporaryDirectory() as temp:
            path = Path(temp)/"pause.mid"
            to_midi(score,path)
            pause, = midi_pauses(path,score)
        self.assertEqual(pause["duration_ms"],100.0)
        self.assertEqual(pause["before_word"],"again")
        self.assertEqual(pause["punctuation"],",")

    def test_pitch_changes_join_location(self):
        from experiments.archive.measure_joins import transitions

        # A slower second half of the left sample pushes the join later.
        score = play_notes([(0,(ON,60,97)),(10,(WHEEL,0,0)),(426,(WHEEL,0,64)),
                            (426,(ON,61,97)),(500,(OFF,60,0)),(900,(OFF,61,0))],self.bank)
        units = {"60":dict(file="60",start=10,stop=400,phones=["d","n"]),
                 "61":dict(file="61",start=20,stop=400,phones=["n","a"])}
        self.assertEqual(list(transitions(score,units)),[])
        join, = transitions(score,units,all_phones=True)
        self.assertEqual(list(transitions(score,units,all_phones=True,indexed=True)),[(1,join)])
        expected = 426+400-(10+416*increment(-2)//PHASE_ONE)
        self.assertEqual(join,((expected+446)//2,"n","join","60","61"))

    def test_all_phase_rows_and_zero_padded_edges(self):
        from experiments.archive.intonation import interpolate, phase_table

        pcm = np.array([32000,-31200,16,-114,7],dtype=np.int16)
        phases = np.arange(len(pcm)*PHASE_ONE,dtype=np.int64)
        samples,frac = np.divmod(phases,PHASE_ONE)
        rows = phase_table()[frac//(PHASE_ONE//256)]
        taps = np.lib.stride_tricks.sliding_window_view(np.pad(pcm,(3,4)),8)[samples]
        expected = np.rint((rows*taps).sum(axis=1)/(1<<21)).clip(-32768,32767)
        np.testing.assert_array_equal(interpolate(pcm,phases),expected)

    def test_center_matches_static_interpolation(self):
        self.assertEqual(increment(0),PHASE_ONE)
        pcm = np.arange(512,dtype=np.int16)*35
        score = play_notes([(0,(ON,60,97)), (512,(OFF,60,0))],self.bank)
        rendered = mix_bent(score,lambda _:pcm)
        np.testing.assert_array_equal(rendered[:512],tuned_pcm(pcm,PHASE_ONE))
        self.assertEqual(len(rendered),512+round(.06*RATE))


class BreathTimingTests(unittest.TestCase):
    def test_boundary_indices_and_threshold(self):
        from experiments.archive.breath_choice import targets, choice
        self.assertEqual(targets([250,119,360]),0)
        self.assertEqual(targets([250,120,180,360]),2)
        position,confidence,risk = choice(np.array([[0],[1],[2]]),[100])
        self.assertEqual(position,3)
        self.assertLess(confidence,risk)
        self.assertLess(risk,1.)

    def test_time_budget_excludes_edges_and_limits_stretch(self):
        from experiments.archive.breath_choice import distribute
        ranges = [(i,i,None) for i in range(1,6)]
        durations = [40]+[1000]*5+[30]
        for focus in (0,.75):
            result = distribute(ranges,durations,[.3,.1],500,focus)
            self.assertAlmostEqual(sum(result)-sum(durations),200,delta=2)
            self.assertEqual(result[::6],[40,30])
            if focus:
                self.assertGreater(result[2],result[3])
        self.assertEqual(max(distribute(ranges,durations,[1.,0],10000,1)),1160)
        self.assertEqual(distribute(ranges,durations,[0,0],500,1),durations)

    def test_short_clause_skips_parser(self):
        from experiments.archive.breath_choice import pace
        self.assertEqual(pace(["good","morning"],[],[20,30],None,{}),[20,30])


class VowelShelfTests(unittest.TestCase):
    def test_phone_weights_follow_stored_clock(self):
        from experiments.archive.vowel_shelf import voiced_weight
        unit = dict(phones=["s","i","m","#"],start=20,anchors=[100,200],stop=320)
        expected = [0,0,.25,.5,.75,1,.5,0,0]
        times = np.array([0,20,70,120,170,220,270,320,340])
        for divisor in (1,2):
            actual = voiced_weight(unit,times//divisor,RATE//divisor)
            np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_frequency_selectivity_and_phase(self):
        from experiments.archive.vowel_shelf import attenuate
        for rate in (RATE,RATE//2):
            t = np.arange(rate)/rate
            src = np.rint(3000*(np.sin(2*np.pi*160*t)+np.sin(2*np.pi*1200*t))).astype("<i2")
            src[0],src[-1] = 1,1
            result = attenuate(src,{"storage_rate":rate},.48,235)
            np.testing.assert_array_equal(result[:8],src[:8])
            np.testing.assert_array_equal(result[-8:],src[-8:])
            gains = (np.fft.rfft(result)[[160,1200]]/np.fft.rfft(src)[[160,1200]])
            self.assertAlmostEqual(gains[0].real,.57,delta=.01)
            self.assertAlmostEqual(gains[1].real,1.,delta=.001)
            self.assertLess(np.max(abs(gains.imag)),.001)

    def test_preserve_quiet_and_looped_units(self):
        from experiments.archive.vowel_shelf import attenuate
        quiet = np.full(4000,80,dtype="<i2")
        quiet[:400] = quiet[-400:] = 1
        np.testing.assert_array_equal(attenuate(quiet,{},.48,235),quiet)
        for key in ("loop","inhale"):
            np.testing.assert_array_equal(attenuate(quiet*10,{key:True},.48,235),quiet*10)

    def test_prediction_excludes_entire_passage(self):
        from experiments.archive.measure_vowel_colour import predict
        cases = np.array(["a","b","a","b"])
        labels = np.array(["i","i","e","e"])
        dry = np.arange(8).reshape(4,2)
        target = dry.astype(float)
        before = predict(cases,labels,dry,target,1)
        target[cases=="a"] += 100
        after = predict(cases,labels,dry,target,1)
        np.testing.assert_array_equal(before[cases=="a"],after[cases=="a"])


class StopJoinTests(unittest.TestCase):
    def test_double_release_requires_a_quiet_trough(self):
        from experiments.archive.stop_join import gesture
        levels = np.full(16,40.)
        levels[4],levels[11] = 55,57
        self.assertEqual(gesture(levels,60,False),(2,5,9.))
        levels[5:11] = 48
        self.assertIsNone(gesture(levels,60,False))
        levels[5:11] = 62
        self.assertEqual(gesture(levels,58,True)[2],4.)

    def test_slots_preserve_non_breath_ticks_and_restore_expression(self):
        from experiments.archive.stop_join import scheduled, CC
        from experiments.archive.midi_speech import DIN_FRAMES as step
        pedal = [CC,53,16]
        base = [(0,[CC,2,80]),(step,pedal),(3*step,[CC,2,100]),(5*step,pedal)]
        actual = scheduled(base,[(step,4*step,6.)])
        self.assertEqual(actual,[(0,[CC,2,80]),(step,pedal),(2*step,[CC,2,40]),
                                 (3*step,[CC,2,50]),(4*step,[CC,2,100]),(5*step,pedal)])
        self.assertEqual(scheduled(base,[(1,step,6.)]),base)

    def test_overlaps_use_the_deepest_cut(self):
        from experiments.archive.stop_join import scheduled, CC
        from experiments.archive.midi_speech import DIN_FRAMES as step
        result = scheduled([],[(0,3*step,6.),(step,2*step,12.)])
        self.assertEqual([m[2] for _,m in result],[40,20,40,80])


class ModulationBankTests(unittest.TestCase):
    def test_recover_envelope_frequency(self):
        from experiments.archive.measure_modulation import modulation
        for rate in (RATE,RATE//2):
            t = np.arange(rate)/rate
            for frequency,index in ((20,0),(40,1),(80,2),(120,3)):
                x = np.sin(2*np.pi*2000*t)*10**(.2*np.cos(2*np.pi*frequency*t))
                self.assertEqual(modulation(x,rate)[1].argmax(),index)

    def test_treble_motion_and_endpoints(self):
        from experiments.archive.modulation_bank import prepare
        from experiments.archive.measure_modulation import modulation
        for rate in (RATE,RATE//2):
            t = np.arange(rate)/rate
            x = 4000*np.sin(2*np.pi*1800*t)*(1+.4*np.sin(2*np.pi*40*t))
            pcm = np.rint(x).astype("<i2")
            pcm[0],pcm[-1] = 1,1
            result = prepare(pcm,{"storage_rate":rate},.35,0)
            self.assertGreater(modulation(result,rate)[1,1],modulation(pcm,rate)[1,1])
            np.testing.assert_array_equal(result[:8],pcm[:8])
            np.testing.assert_array_equal(result[-8:],pcm[-8:])
            np.testing.assert_array_equal(prepare(pcm,{"loop":True},.35,.35),pcm)

    def test_low_modulation_reduction_preserves_energy(self):
        from experiments.archive.modulation_bank import envelope
        t = np.arange(RATE)/RATE
        x = 3000*np.sin(2*np.pi*300*t)*(1+.5*np.cos(2*np.pi*90*t))
        y = x*envelope(x,RATE,(60,145),-.35)
        self.assertAlmostEqual(np.linalg.norm(y)/np.linalg.norm(x),1.)
        self.assertLess(abs(np.fft.rfft(y)[390]),abs(np.fft.rfft(x)[390]))


class LoopMotionTests(unittest.TestCase):
    def test_candidate_loss_and_header_bounds(self):
        from experiments.archive.loop_motion import choose, options
        from experiments.archive.vowel_loop import loop_fields
        x = np.arange(2400)
        signal = np.rint(3000*np.sin(2*np.pi*(x-.5)/200)).astype("<i2")
        unit = dict(start=180,stop=2180,loop=[801,1201])
        choices = list(options(signal,unit))
        self.assertEqual(choices[0],tuple(unit["loop"]))
        self.assertGreater(len(choices),1)
        for a,b in choices:
            loop_fields(a,b,len(signal))
            self.assertTrue(signal[a-1]<=0<signal[a] and signal[b-1]<=0<signal[b])
        before,after = choose(signal,unit,signal[180:2180])
        self.assertLessEqual(after[0],before[0])
        self.assertIn(after[1],choices)

    def test_constant_spectrum_has_no_motion(self):
        from experiments.archive.loop_motion import motion
        np.testing.assert_array_equal(motion(np.full((12,5),42.)),np.zeros((4,5)))


class GatePhaseTests(unittest.TestCase):
    def test_only_move_selected_off_between_reserved_ticks(self):
        from experiments.archive.midi_speech import DIN_FRAMES as step
        from experiments.archive.join_phase import shift_releases
        messages = [(0,[ON,60,97]),(step,[ON,61,97]),(3*step,[OFF,61,0]),
                    (5*step,[WHEEL,0,64]),(7*step,[OFF,60,0]),(9*step,[ON,60,97]),
                    (11*step,[OFF,60,0])]
        previous = messages.copy()
        shift_releases(messages,{0:-1000,1:1000})
        self.assertEqual([t for t,_ in messages],[0,step,4*step,5*step,6*step,9*step,11*step])
        self.assertEqual([m for _,m in messages],[m for _,m in previous])

    def test_release_cannot_cross_a_retrigger(self):
        from experiments.archive.join_phase import release_search
        lag = 50
        t = np.arange(-3*lag,3*lag)*4
        tail = np.sin(2*np.pi*t/200)*5000
        head = np.zeros((1,len(t)))
        for gate,room in ((1,1),(100,1),(1,100)):
            shift,move = release_search(tail,t,head,np.array([0]),np.array([0.]),lag,45,
                                        {"phase_release_ms":2.5},gate,room)
            self.assertEqual(shift,0)
            self.assertTrue(-gate<move<room)

    def test_held_release_matches_the_right_key(self):
        from types import SimpleNamespace
        from experiments.archive.join_phase import align
        from experiments.archive.midi_speech import play_notes
        pitch = RATE/200
        units = {str(k):dict(file=str(k),key=k,velocity=97,frames=4200) for k in (60,61)}
        units["60"]["loop"] = [600,1400]
        events = [dict(key=60,phones=["a","a"],source_join=(1,0,3800),stop=3800,pitch_end=pitch),
                  dict(key=61,phones=["a","n"],source_join=(2,200,4000),centre=200,pitch_start=pitch)]
        messages = [(0,[ON,60,97]),(3600,[ON,61,97]),(3685,[OFF,60,0]),(8000,[OFF,61,0])]
        t = np.arange(4200)
        pcm = {"60":np.rint(12000*np.sin(t*2*np.pi/200)).astype("<i2"),
               "61":np.rint(12000*np.sin(t*2*np.pi/200)*np.clip(t/650,0,1)).astype("<i2")}
        score = dict(events=events,messages=messages.copy())
        engine = SimpleNamespace(units=units,detune=64,bend_range=2,
                                 model={"phase_release_ms":2.5,"phase_release_choices":8})
        align(score,engine,45,load=pcm.__getitem__)
        offsets = {m[1]:t for t,m in score["messages"] if m[0]==OFF}
        self.assertEqual(offsets[61],8000)
        self.assertTrue(0<abs(offsets[60]-3685)<=round(.0025*RATE))
        rendered = play_notes(score["messages"],dict(units=list(units.values()),bend_range=2))
        self.assertEqual(rendered["events"][0]["gate"],offsets[60])


class HeldTakeTests(unittest.TestCase):
    def setUp(self):
        self.sequence = [(dict(phones=list(pair),start=100,stop=3100),False)
                         for pair in ("#m","ma","aa","an","n#")]
        self.sequence[2][0].update(loop=[400,1000],nucleus=True)
        self.take = dict(phones=list("man"),start=200,stop=9500,held_take=True)
        self.inventory = {tuple("man"):[dict(self.take,stop=14500),self.take]}

    def test_choose_complete_recording_by_planned_length(self):
        from experiments.archive.held_takes import collapse, holds
        self.assertEqual(list(holds(self.sequence)),[(2,tuple("man"),9000)])
        result = collapse(self.sequence,[(1,3,"man")],self.inventory,40)
        self.assertEqual(result,[self.sequence[0],(self.take,False),self.sequence[-1]])
        self.assertEqual(collapse(self.sequence,[(1,3,"man")],self.inventory,5),self.sequence)

    def test_reject_cross_word_and_fallback_joins(self):
        from experiments.archive.held_takes import collapse
        for boundary in (1,2):
            words = [(1,boundary,"left"),(boundary+1,3,"right")]
            self.assertEqual(collapse(self.sequence,words,self.inventory,40),self.sequence)
        self.sequence[1] = self.sequence[1][0],True
        self.assertEqual(collapse(self.sequence,[(1,3,"man")],self.inventory,40),self.sequence)

    def test_fallback_pair_advances_one_phone(self):
        from experiments.archive.held_takes import collapse
        pair = [(dict(phones=["s","#"]),True),(dict(phones=["#","m"]),True)]
        seq = [self.sequence[0],*pair,*self.sequence[1:]]
        self.assertEqual(collapse(seq,[(1,3,"left"),(4,4,"right")],self.inventory,40),seq)
        self.assertEqual(len(collapse(seq,[(1,1,"left"),(2,4,"right")],self.inventory,40)),5)


class ReadingRegisterTests(unittest.TestCase):
    def test_pitch_change_preserves_word_intervals(self):
        from experiments.archive.reading_register import adjust
        model = {"weights":{"@bias":26,"@comma":12}}
        targets = [("the",200.),("voice",250.)]
        values = adjust(model,["the","voice"],",",targets)
        self.assertAlmostEqual(1200*np.log2(values[0][1]/200),38)
        self.assertAlmostEqual(values[1][1]/values[0][1],1.25)
        with self.assertRaises(ValueError):
            adjust(model,["a","voice"],",",targets)

    def test_reading_register_excludes_reserved_tracks(self):
        from experiments.archive.book_cases import audit_bank
        for tracks in ([],[3,13],[22]):
            bank = dict(units=[],phrase_model={"reading_register":{"tracks":tracks}})
            with self.assertRaisesRegex(ValueError,"reading register tracks"):
                audit_bank(Path("."),bank,{13,22})

    def test_taper_retains_high_targets(self):
        from experiments.archive.reading_register import adjust
        model = {"weights":{"@bias":32},"taper":[-100,100]}
        words = ["one","two","three"]
        targets = list(zip(words,[180.,214.,240.]))
        output = adjust(model,words,".",targets)
        changes = [1200*np.log2(new/old) for (_,old),(_,new) in zip(targets,output)]
        np.testing.assert_allclose(changes,[32,16,0],atol=1e-8)
        with self.assertRaises(ValueError):
            adjust(dict(model,taper=[1,1]),words,".",targets)

    def test_no_lexical_dependency_at_size_zero(self):
        from experiments.archive.reading_register import fit, predict
        rows = [(i,"one two three".split(),".",np.array([21.,30.,32.])) for i in (1,2,3)]
        model = fit(rows,0)
        self.assertEqual(model["tracks"],[1,2,3])
        self.assertEqual(predict(model,["one"],"."),30.)
        self.assertEqual(predict(model,["unknown"],"."),30.)
        with self.assertRaises(ValueError):
            predict(model,[],".")


class SustainClock(unittest.TestCase):
    def score(self):
        return dict(frames=13000,advance=12000,clauses=[dict(first_event=0)],events=[
            dict(at=0,word_cuts=[(0,0)],direction_targets=[(100,9000,2)]),
            dict(at=500,centre=500,stop=3500,gate=3300,frames=3900,loop=(900,1800)),
            dict(at=4000,word_cuts=[(1000,6000)]),
            dict(at=5000,centre=500,stop=3500,gate=3300,frames=3900,loop=(900,1800),
                 pitch_shape=[[500,2000,3500],[0,12,20]],energy_targets=[(2000,-2)]),
            dict(at=8500,word_cuts=[(1500,7000)])])

    def test_final_periods_preserve_release_phase_and_cross_sample_controls(self):
        from experiments.archive.word_clock import sustain_words
        score = self.score()
        sustain_words(score,[0,13000],[0,0],3,55)
        events = score["events"]
        self.assertEqual(events[1]["gate"],3300)
        self.assertEqual(events[3]["gate"],5100)
        self.assertEqual(events[3]["frames"],5700)
        self.assertEqual(events[3]["pitch_shape"][0],[500,2900,5300])
        self.assertEqual(events[3]["energy_targets"],[(2900,-2)])
        self.assertEqual(events[0]["direction_targets"],[(100,10800,2)])
        self.assertEqual(events[4]["at"],10300)
        self.assertEqual((score["frames"],score["advance"]),(14800,13800))

    def test_precomma_repeat_limit_survives_clock_recovery(self):
        from experiments.archive.word_clock import sustain_words
        for budget,gate in [(3300,3300),(4199,3300),(4200,4200)]:
            score = self.score()
            score["events"][3]["max_gate"] = budget
            sustain_words(score,[0,13000],[0,0],3,55)
            self.assertEqual(score["events"][3]["gate"],gate)

    def test_bend_and_cap_control_period_count(self):
        from experiments.archive.word_clock import sustain_words
        score = self.score()
        sustain_words(score,[0,13000],[-8192,0],3,55,final_only=False)
        self.assertEqual(score["events"][1]["gate"],3300)
        self.assertEqual(score["events"][3]["gate"],4200)
        score = self.score()
        sustain_words(score,[0,13000],[0,0],3,20,final_only=False)
        self.assertEqual(score,self.score())
        with self.assertRaises(ValueError):
            sustain_words(score,[0,13000],[0,0],3,81)


class BreathPairs(unittest.TestCase):
    @staticmethod
    def parse(words):
        return tuple(("NOUN",i-1,"dep") for i in range(len(words)))

    def test_two_word_minimum_and_marginal_probabilities(self):
        from experiments.archive.breath_pairs import arrangements, marginal, target
        x,k = arrangements("one two three four five six".split(),self.parse)
        self.assertEqual(k.tolist(),[[0,0],[1,0],[2,0],[3,0],[1,3]])
        np.testing.assert_allclose(marginal(x,k,np.zeros(x.shape[1])),[.4,.2,.4])
        self.assertEqual(target([500,120,200,140,500],k),4)
        self.assertEqual(target([500,120,300,140,500],k),2)
        self.assertEqual(target([500,0,110,0,500],k),0)

    def test_no_adjacent_breaks_in_short_clauses(self):
        from experiments.archive.breath_pairs import arrangements, marginal
        x,k = arrangements("one two three four".split(),self.parse)
        self.assertEqual(k.tolist(),[[0,0],[1,0]])
        np.testing.assert_allclose(marginal(x,k,np.zeros(x.shape[1])),[.5])


class SpliceGraph(unittest.TestCase):
    def test_pair_correction_and_fixed_loop(self):
        from experiments.archive.splice_colour import solve
        a,b = ("a","stop"),("b","start")
        pitches = {a:120.,b:0.}
        pairs = [("a","b",4)]
        free = solve(pitches,pairs,.5)
        self.assertAlmostEqual(free[a],-40.)
        self.assertAlmostEqual(free[b],40.)
        lock = solve(pitches,pairs,.5,fixed={b})
        self.assertEqual(lock[b],0)
        self.assertAlmostEqual(lock[a],-60.)
        with self.assertRaises(ValueError):
            solve(pitches,[],.5)

    def test_colour_ignores_broadband_gain(self):
        from experiments.archive.splice_colour import solve
        edges = {("a","stop"):np.array([6.,4.,9.]),("b","start"):np.array([0.,-2.,3.])}
        change = solve(edges,[("a","b",4)],1.)
        for x in change.values():
            np.testing.assert_allclose(x,0,atol=1e-8)

    def test_retime_keeps_crossings_and_interior(self):
        from experiments.archive.splice_pitch import adjust
        for rate in (RATE,RATE//2):
            pcm = np.zeros(round(.2*rate),dtype=np.int16)
            pcm[20:-20] = np.rint(15000*np.sin(np.linspace(.01,61*np.pi-.01,len(pcm)-40)))
            unit = dict(file="a",start=round(.004*RATE),stop=round(.196*RATE),storage_rate=rate)
            delta = {("a","start"):85.,("a","stop"):-90.}
            result = adjust(pcm,unit,delta,100)
            np.testing.assert_array_equal(result[:21],pcm[:21])
            np.testing.assert_array_equal(result[-21:],pcm[-21:])
            np.testing.assert_array_equal(result[rate//15:rate//8],pcm[rate//15:rate//8])
            self.assertFalse(np.array_equal(result,pcm))
            self.assertIs(adjust(pcm,dict(unit,loop=[300,600]),delta,100),pcm)

    def test_reference_requires_context_and_window_clearance(self):
        from experiments.archive.splice_reference import position
        key = (2,"boat",("əw",),0)
        a = {key:("əw",1.,1.2)}
        b = {key:("əw",2.,2.4)}
        self.assertAlmostEqual(position(1.1,"əw",a,b),2.2)
        self.assertIsNone(position(1.01,"əw",a,b))
        self.assertIsNone(position(1.1,"a",a,b))
        self.assertIsNone(position(1.1,"əw",a,{}))


class PhaseChain(unittest.TestCase):
    def test_joint_cost_can_change_first_selection(self):
        from experiments.archive.phase_chain import path
        costs = [np.array([0.]),np.array([0.,1.]),np.array([0.])]
        transitions = [np.array([[0.,1.]]),np.array([[5.],[0.]])]
        self.assertEqual(path(costs,transitions),[0,1,0])

    def test_two_attacks_split_unused_wire_time(self):
        from experiments.archive.midi_speech import DIN_FRAMES
        from experiments.archive.phase_chain import choices
        msgs = [(100,[ON,10,50]),(100+DIN_FRAMES+24,[ON,11,70])]
        a,b = [choices(msgs,i,{"loop":[1,2]},None,{},24) for i in range(2)]
        self.assertEqual(a.max(),12)
        self.assertEqual(b.min(),-12)
        self.assertGreaterEqual(msgs[1][0]+b.min()-msgs[0][0]-a.max(),DIN_FRAMES)

    def test_no_one_shot_truncation(self):
        from experiments.archive.phase_chain import choices
        msgs = [(100,[ON,10,50])]
        allowed = choices(msgs,0,dict(frames=110),np.arange(300)*PHASE_ONE,dict(frames=100),24)
        self.assertIn(0,allowed)
        self.assertEqual(allowed.max(),6)

    def test_stable_cycles_win_over_phase_break(self):
        from experiments.archive.phase_chain import cycle_cost, transient
        x = np.sin(2*np.pi*np.arange(420)/52)*10000
        y = x.copy()
        y[210:] *= -1
        a,b = cycle_cost(np.stack([x,y]),52)
        self.assertLess(a,b)
        self.assertFalse(transient(x,RATE))
        x[210] += 18000
        self.assertTrue(transient(x,RATE))

    def test_candidate_waveform_uses_integrated_clock(self):
        from experiments.archive.phase_chain import segment
        data = (np.sin(np.arange(600)*.04)*10000).astype(np.int16)
        event = dict(file="x",at=100,frames=650)
        clock = np.arange(800)*PHASE_ONE
        grid = np.arange(20,780,4)
        actual = segment(event,clock,grid,np.array([0,12]),lambda key:data)
        from experiments.archive.intonation import mix_bent
        for row,move in zip(actual,(0,12),strict=True):
            note = dict(event,at=100+move,frames=650-move)
            score = dict(frames=800,wheel=[],events=[note])
            np.testing.assert_array_equal(row,mix_bent(score,lambda key:data)[grid])


if __name__ == "__main__":
    unittest.main()
