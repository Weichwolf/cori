# SPDX-License-Identifier: GPL-3.0-only
from importlib.util import find_spec
import unittest

import numpy as np

from experiments.archive.comma_context import contexts, preview_words, quantiles
from training.corpus.control_data import check
from training.corpus.corpus_split import EXCLUDED


class LabData(unittest.TestCase):
    def test_inventory(self):
        check(dict(id="01-0000", track=1, role="inventory"))
        for track in EXCLUDED:
            with self.assertRaises(ValueError):
                check(dict(id=f"{track:02}-0000", track=track, role="inventory"))
        with self.assertRaises(ValueError):
            check(dict(id="06-0000", track=1, role="inventory"))

    def test_whole_clauses(self):
        from inference.frontend.clauses import clauses, attach
        self.assertEqual(list(clauses("Dr. White, why now? and unfinished")),
                         [(["dr", "white"], ","), (["why", "now"], "?")])
        onset = [0, 1, 0, 1, 0]
        self.assertFalse(np.array_equal(attach("Why now?", onset), attach("Why now.", onset)))
        with self.assertRaises(ValueError):
            attach("Why now?", [0, 1, 0])

    @unittest.skipUnless(find_spec("vosk"), "Optional corpus locator")
    def test_bounded_text_anchors(self):
        from training.corpus.prepare_corpus import spans
        words = "someone left early mister hare took the small boat".split()
        heard = [{"word": w, "start": i*.55, "end": i*.55+.45} for i, w in enumerate(words)]
        text = "The rat left early. Mister Hare took the small boat;"
        clips = list(spans(text, heard, bounded=True))
        self.assertEqual([row[2] for row in clips], ["mister hare took the small boat;"])
        words = "the fox met mr hare at home".split()
        heard = [{"word": w, "start": i*.75, "end": i*.75+.55} for i, w in enumerate(words)]
        self.assertEqual(list(spans("The fox met Mr. Hare at home", heard, bounded=True)), [])

    def test_stress(self):
        from inference.frontend.clauses import stress_features
        x = stress_features(["return"], ["#", "ɹ", "ɪ", "t", "ɜː", "n", "#"],
                            [0, 1, 0, 0, 0, 0, 0], {("return", 2): 1})
        np.testing.assert_array_equal(np.flatnonzero(x[:, 8]), [4])
        self.assertFalse(x[[0, -1]].any())

    def test_preview(self):
        self.assertIsNone(preview_words("one two three four can'", 5, False))
        self.assertEqual(preview_words("one two three four can't ", 5, False)[-1], "can't")
        self.assertEqual(preview_words("ah! more", 5, False), ("ah", "!"))
        self.assertEqual(preview_words("so", 5, True), ("so",))

    def test_mark(self):
        model = {"comma_context": {"marked": True}}
        text = "he said,"
        self.assertEqual(contexts(text, model, ("ah", "!")), contexts(text+" ah!", model))

    def test_median(self):
        prob = np.zeros(17)
        prob[4] = 1.
        self.assertAlmostEqual(quantiles(prob), 200.)
        with self.assertRaises(ValueError):
            quantiles(prob, .95)


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch control lab")
class Synthesis(unittest.TestCase):
    def test_replay_and_gradients(self):
        import torch
        from experiments.archive.control_net import Controller
        from inference.playback.wav import HOP
        from experiments.archive.control_synth import KINDS, PERIOD, TABLES, Synth
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for kind in KINDS:
                net = Controller(3, kind)
                signals, _, _, _ = net(torch.zeros(2, 12, 12))
                tables = None
                if kind == "wavetable":
                    tables = torch.randn(TABLES, PERIOD, requires_grad=True)
                synth = Synth(kind, "cpu", tables)
                result = synth(signals)
                self.assertEqual(result.shape, (2, 12*HOP))
                self.assertTrue(torch.equal(result, synth(signals.detach())))
                result.square().mean().backward()
                grad = net.head.weight.grad
                self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
                if tables is not None:
                    self.assertGreater(tables.grad.abs().sum(), 0)

    def test_reader(self):
        import torch
        from inference.models.reading_net import Reading
        from inference.frontend.clauses import WIDTH
        from inference.models.vocoder import spectrum
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.zeros(2, 21, 12+WIDTH)
            mask = torch.ones(2, 21, dtype=torch.bool)
            mask[1, 14:] = False
            for attention in (True, False):
                model = Reading(2, 32, attention, True).eval()
                y = model(x, mask)[0]
                self.assertEqual(y.shape, (2, 21, 80))
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(torch.allclose(y[1, :14], model(x[1:, :14], mask[1:, :14])[0][0],
                                               atol=1e-5))
            self.assertEqual(spectrum(torch.zeros(2048)).shape, (9, 80))

    def test_unprinted_pause(self):
        from inference.cli import pronounce
        from inference.frontend.text import SILENCE
        from inference.models.reading_breaks import predict_breaks
        text = "One two three four, five six."
        vocab = {SILENCE:1, "a":2}
        lex = {word:("a",) for word in "one two three four five six".split()}
        features, printed = pronounce(text, lex, vocab, True, breaks={2:.8})
        self.assertEqual(list(printed), [0, 6, 9])
        self.assertEqual(list(np.flatnonzero(features[:, 7])), [1, 2, 4, 5, 7, 8])
        self.assertEqual(features[3, 2], 1)
        self.assertEqual(predict_breaks("No. Only two.", []), {})

    def test_independent_melody(self):
        import torch
        from inference.models.reading_net import Reading
        from inference.frontend.clauses import WIDTH
        from inference.models.reading_melody import attach
        from training.fit.reading_melody import combine

        def state(net):
            return dict(kind="reading", vocab={"#":1}, net=net.state_dict(), width=32,
                        attention=True, phrase=net.phrase is not None)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(39)
            base = Reading(2, 32, pitch_bins=True).eval()
            sources = [Reading(2, 32, phrase=True).eval() for _ in range(2)]
            x = torch.zeros(2, 23, 12+WIDTH)
            valid = torch.ones(2, 23, dtype=torch.bool)
            valid[1, 16:] = False
            prior = base(x, valid)
            combined = combine(state(base), [state(m) for m in sources])
            attach(base, combined)
            result = base.eval()(x, valid)
            expected = torch.stack([m(x, valid)[2] for m in sources]).mean(0)
            torch.testing.assert_close(result[2], expected)
            for index in (1, 3, 4):
                torch.testing.assert_close(prior[index], result[index])
            self.assertFalse(torch.equal(prior[0], result[0]))
            from inference.models.reading_melody import bands
            gains = torch.tensor([-.4, .2, .1, .01])
            attach(base, dict(combined, band_gain=gains))
            tuned = base.eval()(x, valid)
            correction = bands(expected, valid*result[3].sigmoid()) @ gains
            torch.testing.assert_close(tuned[2], expected+correction)
            for index in (1, 3, 4):
                torch.testing.assert_close(tuned[index], result[index])
            base.pitch_gain = 1.2
            torch.testing.assert_close(base(x, valid)[2][1, :16],
                                       base(x[1:, :16], valid[1:, :16])[2][0])
            with self.assertRaises(ValueError):
                combine(state(base), [dict(state(sources[0]), vocab={})])

    def test_prospect_noun(self):
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce
        reduced = ("p", "ɹ", "ə", "s", "p", "ɛ", "k", "t")
        lex = dict(prospect=reduced, the=("ə",), an=("ə",), exciting=("k",), to=("t",))
        vocab = {p: i+1 for i, p in enumerate([SILENCE, "ɒ", "a", *dict.fromkeys(reduced)])}

        def vowel(text, **options):
            rows, _ = pronounce(text, lex, vocab, clauses=True, **options)
            return rows[-7, 2]

        self.assertEqual(vowel("the prospect"), vocab["ɒ"])
        self.assertEqual(vowel("an exciting prospect"), vocab["ɒ"])
        self.assertEqual(vowel("to prospect"), vocab["ə"])
        self.assertEqual(vowel("the prospect", variants={"prospect": reduced}), vocab["ə"])
        self.assertEqual(lex["prospect"], reduced)
        lex["prospect"] = (*reduced[:2], "a", *reduced[3:])
        self.assertEqual(vowel("the prospect"), vocab["a"])

    def test_diphthong_endings(self):
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce, DIPHTHONGS
        lex = {w: pair[0] for w, pair in DIPHTHONGS.items()}
        symbols = sorted({p for pair in DIPHTHONGS.values() for phones in pair for p in phones})
        vocab = {p:i+1 for i,p in enumerate([SILENCE]+symbols)}
        for word, (original, expected) in DIPHTHONGS.items():
            text = word.replace("cafe", "café")
            rows, _ = pronounce(text, lex, vocab, clauses=True)
            self.assertEqual(rows[1:-1, 2].tolist(), [vocab[p] for p in expected])
            self.assertEqual(lex[word], original)
        lex["cafe"] = ("k", "a")
        rows, _ = pronounce("Cafe", lex, vocab, clauses=True)
        self.assertEqual(rows[1:-1, 2].tolist(), [vocab["k"], vocab["a"]])

    def test_clause_pitch(self):
        import torch
        from inference.frontend.text import SILENCE
        from inference.cli import pronounce
        from inference.models.control_frames import expand
        from inference.models.reading_net import Melody
        from inference.models.reading_melody import clause_pitch

        vocab = {SILENCE:1, "a":2}
        lex = {w:("a",) for w in ("one", "two", "three")}
        features, _ = pronounce("One, two three.", lex, vocab, True)
        frames = torch.tensor(expand(features, np.full(len(features), 4)))
        batch = torch.stack([frames, frames])
        valid = torch.ones(batch.shape[:2], dtype=torch.bool)
        valid[1, 12:] = False
        source = Melody(3, 32, True, False, True).eval()
        local = clause_pitch([source], batch, valid)
        for part in (slice(0, 12), slice(12, None)):
            expected = source.analyze(batch[:1, part], valid[:1, part])[2][0]
            torch.testing.assert_close(local[:1, part], expected)
        torch.testing.assert_close(local[1, :12], local[0, :12])
        self.assertFalse(local[1, 12:].any())

    def test_predicted_word_clock(self):
        from inference.models.control_frames import expand
        from experiments.neural.predicted_clock import passages, word_clock
        spans = [[0, 10, 0, 2], [10, 15, 2, 4], [16, 20, 4, 5], [20, 22, 6, 7]]
        self.assertEqual(list(passages(spans)), [spans[:2], spans[2:3], spans[3:]])
        phones = np.zeros((5, 10))
        phones[:, 7] = [0, 1, 1, 0, 1]
        counts = np.array([6, 3, 25, 100, 4])
        np.testing.assert_array_equal(word_clock(expand(phones, counts)),
                                      np.repeat([-1, 0, 1, 1, 2], counts))

    def test_predicted_word_pitch_targets(self):
        from experiments.neural.predicted_clock import voiced_targets
        words = np.array([-1, 0, 0, 0, 1, 1, 2, 2, 3])
        active = np.array([1, 1, 0, 1, 1, 1, 1, 1, 0], dtype=bool)
        labels = np.array([0, 0, 0, 0, 1, 2, 3])
        hz = np.array([200, 0, 220, 230, 0, 190, 210])
        np.testing.assert_array_equal(voiced_targets(words, active, labels, hz),
                                      [0, 200, 0, 230, 0, 0, 190, 190, 0])
        self.assertFalse(voiced_targets(words, active, labels, hz*0).any())

    def test_split_accent_padding(self):
        import torch
        from inference.models.reading_accent import Accent
        from inference.frontend.clauses import WIDTH, STRESS_WIDTH
        net = Accent(phrase=True).eval()
        x = torch.randn(1, 50, 12+WIDTH+STRESS_WIDTH)
        valid = torch.arange(50)[None] < 29
        pitch, prob, energy = torch.rand(3, 1, 50)
        torch.testing.assert_close(net(x, valid, pitch, prob, energy), pitch)
        with torch.no_grad():
            net.phrase.project[-1].weight.normal_(0, .1)
            net.head[-1].weight.normal_(0, .1)
        y = net(x, valid, pitch, prob, energy)
        short = net(*(v[:, :29] for v in (x, valid, pitch, prob, energy)))
        torch.testing.assert_close(y[:, :29], short)
        torch.testing.assert_close(y[:, 29:], pitch[:, 29:])

    def test_accent_mask(self):
        import torch
        from inference.models.reading_accent import Accent
        from inference.frontend.clauses import WIDTH, STRESS_WIDTH
        net = Accent().eval()
        x = torch.randn(1, 38, 12+WIDTH+STRESS_WIDTH)
        valid = torch.arange(38)[None] < 21
        pitch, prob, energy = torch.rand(3, 1, 38)
        torch.testing.assert_close(net(x, valid, pitch, prob, energy), pitch)
        with torch.no_grad():
            net.head[-1].weight.normal_(0, .1)
        y = net(x, valid, pitch, prob, energy)
        short = net(*(v[:, :21] for v in (x, valid, pitch, prob, energy)))
        torch.testing.assert_close(y[:, :21], short)
        torch.testing.assert_close(y[:, 21:], pitch[:, 21:])

    def test_local_accent_preserves_pitch_offset(self):
        import torch
        from inference.models.reading_accent import Accent
        from inference.frontend.clauses import WIDTH, STRESS_WIDTH
        net = Accent(local=True).eval()
        x = torch.randn(2, 22, 12+WIDTH+STRESS_WIDTH)
        valid = torch.arange(22)[None] < torch.tensor([[11], [22]])
        pitch, prob, energy = torch.rand(3, 2, 22)
        with torch.no_grad():
            net.head[-1].bias.fill_(.5)
        torch.testing.assert_close(net(x, valid, pitch, prob, energy), pitch)

    def test_accent_playback(self):
        from experiments.neural.accent_playback import scores
        target = np.array([[1., 3., 2., 0., -1., -2., -3.]])
        metrics = scores(target+100, target)
        self.assertEqual(metrics["pitch"], 100)
        self.assertEqual(metrics["shape"], 0)
        self.assertEqual(metrics["peak_time_percent"], 0)
        self.assertEqual(metrics["release"], 0)
        self.assertEqual(metrics["span"], 6)

    def test_accent_sampling(self):
        import torch
        from inference.frontend.clauses import WIDTH, STRESS_WIDTH, word_features
        from experiments.neural.accent_trials import curves, nuclei, objective
        x = torch.zeros(2, 9, 13+WIDTH+STRESS_WIDTH)
        x[:, :, -2] = (torch.arange(9)+.5)*2/9-1
        x[:, :, -3] = np.log(9/7)
        x[:, :, -1] = 194
        x[:, :, 10+WIDTH+3] = 1
        x[0, :, 10+WIDTH+8] = 1
        x[1, :, 10+WIDTH+6] = .25
        x[1, :, 10:10+WIDTH] = torch.tensor(word_features(["rain"], "."))
        self.assertTrue(nuclei(x).all())
        x[1, 4, -1] = 0
        valid = torch.ones(2, 9, dtype=torch.bool)
        b, ix = curves(x, valid)
        self.assertEqual(b.tolist(), [[0]])
        self.assertEqual(ix.tolist(), [[0, 1, 3, 4, 5, 7, 8]])
        for mode in ("plain", "motion", "range", "spread", "phrase"):
            y = torch.ones(2, 9, requires_grad=True)
            loss = objective(y, y.detach(), valid, x, mode)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(y.grad).all())

    def test_question_features(self):
        from inference.models.reading_questions import features
        for word in ("won't", "didn't", "can", "is"):
            self.assertEqual(features([word, "you"]), [1, 0, 0, 1, 0, 0])
        self.assertEqual(features(["who's", "there"])[:3], [0, 1, 0])
        self.assertEqual(features(["you"]*13), [0, 0, 1, 0, 0, -1])

    def test_question_endings(self):
        import torch
        from inference.models.control_frames import expand
        from inference.models.reading_questions import CENTS, FRAMES, adjust, annotate

        phones = np.zeros((6, 10))
        phones[:, 2] = [2, 1, 2, 2, 2, 2]
        phones[:, 7] = [1, 0, 1, 1, 1, 1]
        counts = np.array([20, 5, 10, 5, 5, 3])
        raw = expand(phones, counts)
        frames = annotate("Can? Why now? Dr. White.", phones, counts, raw, 1)
        np.testing.assert_array_equal(frames[:, -2:], raw[:, -2:])
        x = torch.from_numpy(frames)[None]
        valid = torch.ones((1, len(raw)), dtype=torch.bool)
        valid[:, 39] = False
        pitch = torch.zeros_like(valid, dtype=torch.float32)
        voice = torch.ones_like(pitch)
        voice[:, 8] = -1
        weights = torch.zeros(6, FRAMES)
        weights[0] = torch.arange(FRAMES)+1
        weights[1] = -weights[0]
        y = adjust(x, valid, pitch, voice, weights)[0]/CENTS
        indices = [0, 2, 3, 19, 20, 24, 25, 38, 39, 40, 47]
        torch.testing.assert_close(y[indices], torch.tensor(
            [0, 0, 16, 1, 0, 0, -14, -1, 0, 0, 0], dtype=y.dtype))
        with self.assertRaises(ValueError):
            annotate("Can?", phones, counts, raw, 1)

    def test_separate_phone_clock(self):
        import torch
        from training.fit.reading_clock import combine
        from inference.models.reading_net import Reading, PhoneTiming
        from inference.frontend.clauses import WIDTH
        def state(net):
            return dict(kind="reading", vocab={"#":1}, net=net.state_dict(), width=32, clauses=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            acoustic = Reading(2, 32, phrase=True)
            source = Reading(2, 32)
            config = state(source)
            config["pronunciations"] = {"word": ("w",)}
            mixed = combine(state(acoustic), config)
            self.assertEqual(mixed["pronunciations"], config["pronunciations"])
            clock = PhoneTiming(2, 32)
            clock.load_state_dict(mixed["timing"])
            inputs = torch.zeros(43, 10+WIDTH)
            torch.testing.assert_close(clock.phones(inputs)[1], source.phones(inputs)[1])
            torch.testing.assert_close(mixed["net"]["mel.1.weight"], acoustic.mel[1].weight)
            with self.assertRaises(ValueError):
                combine(state(acoustic), dict(config, vocab={"a":1}))

    def test_glide_variants(self):
        from inference.models.reading_pronunciation import restore_glides
        from inference.frontend.labial import Pronunciations
        lex = Pronunciations()
        lex.update(square=("s", "k", "ɛː"), quick=("k", "w", "ɪ", "k"),
                   squirrel=("s", "k", "ɪ", "ə", "l"))
        lex.rounded.update(square=(1,), quick=(0,), squirrel=(1,))
        variants = {}
        restore_glides(lex, variants)
        self.assertEqual(variants["square"], ("s", "k", "w", "ɛː"))
        self.assertNotIn("quick", variants)
        self.assertEqual(variants["squirrel"], ("s", "k", "w", "ɪ", "ɹ", "ə", "l"))

    def test_inhale(self):
        import torch
        from inference.models.reading_inhale import Inhale, condition
        from inference.frontend.clauses import WIDTH
        with torch.random.fork_rng(devices=[]):
            model = Inhale()
            x = torch.zeros(1, 4, WIDTH+12)
            x[..., 2] = torch.tensor([2, 1, 1, 1])
            x[..., -2] = (torch.tensor([90., 40., 65., 90.])/7).log()
            mel = torch.full((1, 4, 80), -10.)
            median, upper = model(x)
            self.assertTrue((upper >= median).all())
            source = condition(model, x, mel, "long")
            torch.testing.assert_close(source[:, :2], mel[:, :2])
            expected = torch.lerp(median, upper, .6)
            torch.testing.assert_close(source[:, 2], (mel[:, 2]+expected[:, 2])/2)
            torch.testing.assert_close(source[:, 3], expected[:, 3])

    def test_reading_pronunciation(self):
        from collections import Counter
        from training.fit.reading_pronunciation import recover
        def choose(word, old, new, count=8):
            return recover(word, tuple(old), Counter({tuple(new):count, tuple(old):3}))
        self.assertEqual(choose("three", "tri", "θri"), tuple("θri"))
        self.assertEqual(choose("three", "tri", "θri", 5), tuple("tri"))
        self.assertEqual(choose("asked", "ast", "askt"), tuple("askt"))
        self.assertEqual(choose("living", "livin", "liviŋ"), tuple("liviŋ"))
        self.assertEqual(choose("elude", "lud", "əlud"), tuple("əlud"))
        self.assertEqual(choose("read", "rid", "rɛd"), tuple("rid"))
        self.assertEqual(choose("used", "juzd", "juz"), tuple("juzd"))

    def test_phrase_context(self):
        import torch
        from inference.models.reading_net import PhraseContext
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            context = PhraseContext(32).eval()
            x = torch.randn(2, 48, 32)
            valid = torch.ones(2, 48, 1, dtype=torch.bool)
            valid[0, 13:] = False
            initial = context(x, valid)
            self.assertEqual(initial.count_nonzero(), 0)
            initial.sum().backward()
            self.assertGreater(context.project[-1].weight.grad.abs().sum(), 0)
            context.project[-1].reset_parameters()
            y = context(x, valid)
            self.assertEqual(y[0, 13:].count_nonzero(), 0)
            torch.testing.assert_close(y[:1, :13], context(x[:1, :13], valid[:1, :13]))

    def test_gap_boundary(self):
        import torch
        from inference.models.reading_gaps import BINS, boundaries, median
        markers = list(boundaries("Dr. Jones, are you sure?! I am."))
        self.assertEqual([(i, m) for i, m, _ in markers], [(2, ","), (5, "?")])
        distribution = torch.eye(BINS)
        self.assertEqual(median(distribution)[0], 0)
        self.assertEqual(median(distribution)[5], 250)
        self.assertFalse(list(boundaries("Yes.")))
        from inference.models.reading_gaps import durations, network
        model = network(len(markers[0][2])).state_dict()
        result = durations("Dr. Jones, are you sure?! I am.", model, ",")
        self.assertEqual(len(result), 2)
        self.assertGreaterEqual(result[0], 0)
        self.assertIsNone(result[1])

    def test_movement(self):
        import torch
        from training.fit.reading_net import movement
        x = torch.arange(16).float()[None]
        voiced = torch.ones_like(x)
        self.assertEqual(movement(x+3, x, voiced), 0)
        self.assertGreater(movement(x*2, x, voiced), 0)
        self.assertEqual(movement(x*2, x, voiced*0), 0)

    def test_wave_head(self):
        import torch
        from experiments.archive.control_net import Controller
        for kind in ("conv", "frames"):
            net = Controller(2, kind, pitch_head=True).eval()
            audio = net(torch.zeros(1, 12, 12))[0]
            self.assertEqual(audio.shape, (1, 1920))
            self.assertTrue(torch.equal(audio, net(torch.zeros(1, 12, 12))[0]))
            audio.square().mean().backward()
            self.assertGreater(net.wave.output.weight.grad.abs().sum(), 0)

    def test_padding(self):
        import torch
        from experiments.archive.control_net import Distance
        valid = torch.arange(32)[None] < 16
        target = torch.zeros(1, 32*160)
        signal = target.clone()
        signal[:, 16*160:] = 1.
        self.assertEqual(Distance("cpu")(signal, target, valid).item(), 0.)

    def test_clock(self):
        from inference.models.control_frames import context, expand
        f = context(["a", "b"], [1, 0], {"a": 1, "b": 2})
        x = expand(f, np.array([2, 1]))
        np.testing.assert_equal(x[:, 2], [1, 1, 2])
        np.testing.assert_equal(x[:, -1], [-.5, .5, 0.])


if __name__ == "__main__":
    unittest.main()
