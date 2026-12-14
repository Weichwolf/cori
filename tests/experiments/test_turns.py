# SPDX-License-Identifier: GPL-3.0-only
"""Sentence gap context, chunk boundaries and frozen evaluation checks."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TurnTests(unittest.TestCase):
    def test_ordinal_gap_bands_follow_probability_mass(self):
        import torch
        from inference.models.reading_turns import GAP_BINS, GAP_STEP, MIN_SECONDS, gap_quantile

        weights = torch.zeros(2, GAP_BINS)
        weights[0, 3] = 1
        weights[1, 3] = .45
        weights[1, 15] = .55
        cdf = weights.cumsum(-1)
        self.assertAlmostEqual(gap_quantile(cdf, .5)[0].item(), MIN_SECONDS+3*GAP_STEP)
        self.assertLess(gap_quantile(cdf, .4)[1].item(), .5)
        self.assertGreater(gap_quantile(cdf, .5)[1].item(), .9)

    def test_boundaries_and_context(self):
        from inference.models.reading_turns import seams, eligible
        text = '“Well, are we there?” The train stopped.\n\n“Wait!” she cried.'
        a, b, c = seams(text)
        self.assertEqual([a[0], b[0], c[0]], [1, 2, 3])
        self.assertEqual(a[1][4:7], [True, False, True])
        self.assertEqual(a[2][0][0], ["well", ",", "are", "we", "there"])
        self.assertTrue(b[1][3])
        self.assertTrue(c[1][7])
        self.assertEqual([eligible(r) for r in (a, b, c)], [True, False, False])

    def test_protect_paragraph_and_inverted_tag(self):
        from inference.models.reading_turns import seams, eligible
        a, b = seams('“Why?” said the driver.\n\nNothing moved.')
        self.assertTrue(a[1][8])
        self.assertFalse(eligible(a))
        self.assertFalse(eligible(b))
        self.assertFalse(eligible(next(seams("Now!\n\nStart the clock."))))

    def test_adjust_only_selected_boundaries(self):
        from inference.models.reading_turns import adjust
        from inference.models.vocoder import RATE, STEP
        counts = np.arange(10)+3
        with patch('inference.models.reading_turns.predict', return_value=[.83]):
            adjust("Stop, please! Go. Yes.", False, [2, 4, 6], counts, {"selective": True})
        expected = np.arange(10)+3
        expected[4] = round(.83*RATE/STEP)
        np.testing.assert_array_equal(counts, expected)

    def test_stream_credits_previous_tail(self):
        from inference.models.reading_turns import adjust
        from inference.models.vocoder import RATE, STEP
        for tail in (15, 120):
            counts = np.array([5, 10, 7])
            with patch('inference.models.reading_turns.predict', return_value=[.83]) as mock:
                adjust("She left.", False, [], counts, {}, ('Back now?”', tail, True))
            self.assertEqual(mock.call_args.args[0][0][1][4:6], [True, False])
            self.assertEqual(counts[0], max(5, round(.83*RATE/STEP)-tail))

    def test_stream_unmarked_cut_never_invents_a_boundary(self):
        from inference.models.reading_turns import adjust
        counts = np.array([6, 9, 8, 7])
        with patch('inference.models.reading_turns.predict', return_value=[.8]) as mock:
            adjust("there? Yes.", False, [2], counts, {}, ("Are we", 12, False))
        self.assertEqual(len(mock.call_args.args[0]), 1)
        self.assertEqual(counts[0], 6)

    def test_known_successor_uses_both_ends_of_gap(self):
        from inference.models.reading_turns import adjust

        left = np.array([6, 11, 80])
        right = np.array([6, 12, 30])
        config = dict(dialogue=True)
        with patch('inference.models.reading_turns.predict', return_value=[.35]):
            adjust('“Wait!”', False, [], left, config, following='He ran.')
            adjust('He ran.', False, [], right, config, previous=('“Wait!”', left[-1], False))
        self.assertEqual(left[-1], 15)
        self.assertEqual(left[-1]+right[0], 30)

    def test_dialogue_scope_protects_paragraph_breaks(self):
        from inference.models.reading_turns import adjust

        counts = np.array([6, 11, 80])
        with patch('inference.models.reading_turns.predict', return_value=[]) as mock:
            adjust('“Wait!”', False, [], counts, dict(dialogue=True), following='\n\nHe ran.')
        self.assertEqual(mock.call_args.args[0], [])
        self.assertEqual(counts[-1], 80)

    def test_frozen_panel_required(self):
        from pathlib import Path
        import tempfile
        from experiments.neural.turn_score import collect
        with tempfile.TemporaryDirectory() as folder, patch("experiments.neural.turn_score.validation", return_value={"a": None}):
            with self.assertRaisesRegex(ValueError, "Missing frozen reading"):
                collect(Path(folder), ["inverted"])

    def test_waveform_pause_edit_preserves_speech_and_changes_only_gap_length(self):
        from experiments.neural.turn_playback import retime_pauses
        from inference.models.vocoder import STEP

        source = np.zeros((9, 12))
        source[:, 2] = [1, 1, 2, 2, 1, 3, 4, 1, 1]
        source[[2, 5, 6], 7] = 1
        source[[2, 5, 6], -1] = -.9
        schedule = source[[2, 3, 4, 4, 4, 5, 1, 6, 7]].copy()
        schedule[schedule[:, 2] != 1, 0] = 5
        audio = np.arange(len(source)*STEP, dtype=np.int16)
        gain = audio.astype(np.float32)/1000
        edited, envelope, control = retime_pauses(audio, gain, source, schedule, 1)
        original_speech = source[:, 2] != 1
        edited_speech = schedule[:, 2] != 1
        self.assertEqual(len(edited), len(schedule)*STEP)
        np.testing.assert_array_equal(edited.reshape(-1, STEP)[edited_speech],
                                      audio.reshape(-1, STEP)[original_speech])
        np.testing.assert_array_equal(envelope.reshape(-1, STEP)[edited_speech],
                                      gain.reshape(-1, STEP)[original_speech])
        np.testing.assert_array_equal(control[edited_speech], source[original_speech])
        np.testing.assert_array_equal(edited[6*STEP:7*STEP], 0)
        schedule[5, 2] = 5
        with self.assertRaisesRegex(ValueError, "same speech phone and word clock"):
            retime_pauses(audio, gain, source, schedule, 1)

    def test_blend_and_tail_use_same_total(self):
        from inference.models.reading_turns import adjust
        from inference.models.vocoder import RATE, STEP
        full = np.array([5, 11, 35, 12, 5])
        stream = np.array([5, 12, 5])
        config = dict(weight=.5)
        with patch('inference.models.reading_turns.predict', return_value=[1.]):
            adjust("Go! Now.", False, [2], full, config)
            adjust("Now.", False, [], stream, config, ("Go!", 30, False))
        self.assertEqual(full[2], round((35+RATE/STEP)/2))
        self.assertEqual(stream[0]+30, full[2])

    def test_deferred_stream_gap_can_be_shorter_than_the_old_tail(self):
        from inference.models.reading_turns import adjust
        from inference.models.vocoder import RATE, STEP

        left = np.array([6, 10, 70])
        right = np.array([6, 11, 70])
        config = dict(deferred=True, within_paragraph=True)
        with patch("inference.models.reading_turns.predict", side_effect=[[], [.36]]):
            adjust("He waited.", False, [], left, config, streaming=True)
            adjust("Nobody came.", False, [], right, config, previous=("He waited.", left[-1], False),
                   streaming=True)
        self.assertEqual(left[-1], 6)
        self.assertEqual(left[-1]+right[0], round(.36*RATE/STEP))

    def test_deferred_pauses_preserve_layout_and_unmarked_cuts(self):
        from inference.models.reading_turns import adjust

        counts = np.array([90, 15, 30])
        with patch("inference.models.reading_turns.predict", return_value=[]) as estimate:
            adjust("\n\nIt was getting", False, [], counts, dict(deferred=True, within_paragraph=True),
                   previous=("The rain began.", 6, False), streaming=True)
        self.assertEqual(estimate.call_args.args[0], [])
        np.testing.assert_array_equal(counts, [90, 15, 30])

    def test_training_cache_rejects_development(self):
        from unittest.mock import Mock
        from experiments.neural.turn_data import training_data
        path = Mock()
        path.read_bytes.return_value = b'[["211-0031", "What? Why?", [1000]]]'
        with self.assertRaisesRegex(ValueError, "Development"):
            training_data(path)

    def test_period_before_speech_only_within_paragraph(self):
        from experiments.evaluation.quoted_periods import selected

        self.assertEqual(selected('“Go,” she said. “Come back. Stay here.”'), {3: False, 5: True})
        self.assertEqual(selected('“Why? Come back! Stay here.” She waited.'), {})
        self.assertEqual(selected('“Go,” she said.\n\n“Come back.”'), {})

    def test_quoted_period_across_stream_windows(self):
        from inference.models.reading_turns import adjust
        from inference.models.vocoder import RATE, STEP

        config = dict(quoted_periods=True, buffered=True)
        before, after = np.array([6, 10, 61]), np.array([6, 10, 61])
        with patch("inference.models.reading_turns.predict", return_value=[.49]):
            adjust('“Go now.', False, [], before, config, following='Come back.”')
            adjust('Come back.”', True, [], after, config, previous=('“Go now.', before[-1], False))
        self.assertEqual(before[-1]+after[0], round(.49*RATE/STEP))
        self.assertEqual(after[-1], 61)

    def test_continuous_period_needs_the_same_open_quote(self):
        from experiments.evaluation.continuous_periods import locations
        from inference.models.reading_turns import boundary

        self.assertEqual(locations('“Wait,” she said. “Stay here. I shall return.”'), [5])
        for text in ('“Go now.” “Stay here.”', '"Go now." "Stay here."',
                     '“Go now.\n\n“Stay here.”', '“Go now!” he called. “Stay here.”',
                     '“Go now? Stay here.”', 'He went. She left.'):
            self.assertEqual(locations(text), [])
        self.assertIsNotNone(boundary('Go now.', 'Stay here.”', True, continuous=True))
        self.assertIsNone(boundary('Go now.”', '“Stay here.”', True, continuous=True))
        self.assertIsNone(boundary('Go now.', '\n\n“Stay here.”', True, continuous=True))

    def test_quiet_cut_preserves_a_pulse_in_the_centre(self):
        from inference.playback.reading_pauses import resize_pause

        noise = np.zeros(16000, dtype=np.int16)
        noise[7900:8100] = 8000
        self.assertFalse(resize_pause(noise, 12000).any())
        kept = resize_pause(noise, 12000, quiet=True)
        self.assertEqual(len(kept), 12000)
        self.assertEqual(np.count_nonzero(kept == 8000), 200)
        for size in (0, 1, 2, 5, 8000, 16000, 18000):
            self.assertEqual(len(resize_pause(noise, size, quiet=True)), size)

    def test_quiet_cut_keeps_uniform_silence_centred(self):
        from inference.playback.reading_pauses import resize_pause

        wave = np.zeros(12000, dtype=np.int16)
        wave[:100] = 99
        wave[-100:] = -77
        np.testing.assert_array_equal(resize_pause(wave, 7000, quiet=True), resize_pause(wave, 7000))

    def test_continuous_graph_matches_unexported_predictions(self):
        import torch
        from inference.backends.reading_graphs import installed
        from inference.models.reading_turns import network, predict, seams
        from training.export.export_complete_coreml import Capture, PROBE

        rows = list(seams(PROBE, continuous=True))
        self.assertTrue(rows)
        states = [network(20, 8).state_dict() for _ in range(3)]
        config = dict(mode="context", width=8, states=states)
        expected = predict(rows, config)
        capture = Capture()
        with installed(capture):
            self.assertEqual(predict(rows, dict(config, continuous=True)), expected)
        model, inputs = capture.graphs["continuous_period"]
        model.requires_grad_(False)
        traced = torch.jit.trace(model, (inputs[0].clone(),), check_trace=False)
        x = inputs[0].repeat(3, 1)
        torch.testing.assert_close(traced(x), model(x))
