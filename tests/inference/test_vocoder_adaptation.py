# SPDX-License-Identifier: GPL-3.0-only
"""Verify generator isolation, layer selection and spectral motion masks."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class TestAdaptedVocoder(unittest.TestCase):
    def test_vocos_tail_changes_only_the_selected_decoder(self):
        import torch
        from inference.cli import vocoder
        from inference.models.vocos_decoder import ASSETS
        from inference.playback.reading_stream import blocks

        if not (ASSETS/"vocos/pytorch_model.bin").exists():
            self.skipTest("No local Vocos decoder")
        with torch.inference_mode():
            state = {"vocoder": "vocos"}
            original = vocoder("cpu", state)
            mel = torch.full((1, 87, 80), -5.)
            audio = original(mel)
            tail = original.network.convnext[-2:].state_dict()
            tail["1.gamma"] = tail["1.gamma"]+.03
            state.update(vocos_projection=original.network.out.state_dict(), vocos_tail=tail)
            edited = vocoder("cpu", state)
            self.assertEqual(edited.context, original.context)
            self.assertFalse(torch.equal(edited(mel), audio))
            torch.testing.assert_close(original(mel), audio, rtol=0, atol=0)
            streamed = torch.cat(list(blocks(mel, edited, size=17)))
            torch.testing.assert_close(streamed, edited(mel)[0], rtol=1e-4, atol=2e-5)

    def test_vocos_input_adapter_has_separate_state_and_streaming_context(self):
        import torch
        from inference.cli import vocoder
        from inference.models.vocos_decoder import ASSETS, MelInputAdapter
        from inference.playback.reading_stream import blocks

        if not (ASSETS/"vocos/pytorch_model.bin").exists():
            self.skipTest("No local Vocos decoder")
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(881)
            state = {"vocoder": "vocos"}
            original = vocoder("cpu", state)
            mel = torch.randn(1, 87, 80)*.5-5.
            audio = original(mel)
            model = MelInputAdapter(12)
            model.layers[-1].weight.normal_(0, .02)
            state["vocos_input_adapter"] = {"width": 12, "weights": model.state_dict()}
            edited = vocoder("cpu", state)
            self.assertIs(edited.network, original.network)
            self.assertGreater(edited.context, original.context)
            result = edited(mel)[0]
            self.assertFalse(torch.equal(result, audio[0]))
            torch.testing.assert_close(original(mel), audio, rtol=0, atol=0)
            streamed = torch.cat(list(blocks(mel, edited, size=17)))
            torch.testing.assert_close(streamed, result, rtol=1e-4, atol=2e-5)

    def test_motion(self):
        import torch
        from experiments.neural.adapt_vocoder import flux
        target = torch.zeros(1, 24, 80)
        valid = torch.arange(24)[None] < 16
        output = target+1.
        output[:, 16:] = 4.
        self.assertEqual(float(flux(output, target, valid)), 0.)
        output[:, 6] = 3.
        self.assertGreater(float(flux(output, target, valid)), 0.)

    def test_selection(self):
        from types import SimpleNamespace
        from experiments.neural.adapt_vocoder import layers
        names = ("conv_pre", "ups.1", "resblocks.5.convs1.2", "ups.2", "resblocks.8.convs2.1",
                 "ups.3", "resblocks.11.convs2.0", "conv_post")
        decoder = SimpleNamespace(layers=dict.fromkeys(names))
        self.assertEqual(tuple(layers(decoder, 1)), names[5:])
        self.assertEqual(tuple(layers(decoder, 2)), names[3:])
        self.assertEqual(tuple(layers(decoder, 4)), names)
        with self.assertRaises(ValueError):
            layers(decoder, 0)

    def test_isolated_playback(self):
        import torch
        from inference.models.vocoder import CHECKPOINT
        from inference.cli import vocoder
        if not CHECKPOINT.exists():
            self.skipTest("No local vocoder")
        with torch.inference_mode():
            original = vocoder("cpu")
            mel = torch.full((1, 12, 80), -4.)
            audio = original(mel)
            weight, bias = original.layers["conv_post"]
            state = {"generator": {"conv_post": (weight, bias+.1)}}
            other = vocoder("cpu", state)
            self.assertIs(original.layers["conv_pre"], other.layers["conv_pre"])
            self.assertFalse(torch.equal(other(mel), audio))
            torch.testing.assert_close(vocoder("cpu", {})(mel), audio, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                original.adapted({"conv_post": (weight, weight)})
            with self.assertRaises(ValueError):
                original.adapted({"missing": (weight, bias)})
