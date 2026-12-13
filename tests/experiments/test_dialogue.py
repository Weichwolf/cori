# SPDX-License-Identifier: GPL-3.0-only
"""Quote restoration, streaming and dialogue-only conditioning."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional neural speech lab")
class DialogueTests(unittest.TestCase):
    def test_quotes(self):
        from inference.models.reading_dialogue import quoted
        first, state = quoted('She said, “I can’t.')
        self.assertEqual(first, [False, False, True, True])
        self.assertTrue(state)
        self.assertEqual(quoted('Please wait.” He sat.', state), ([True, True, False, False], False))
        self.assertEqual(quoted('"USB 12" now'), ([True]*5+[False], False))
        self.assertEqual(quoted('“One. “Two.”'), ([True, True], False))

    @unittest.skipUnless(find_spec("vosk"), "Optional corpus tools")
    def test_clip_edges(self):
        from training.fit.dialogue_trials import restore
        clips = [dict(id="a", text="stay."), dict(id="b", text="i am here. she ran.")]
        self.assertEqual(dict(restore('She said, “Stay. I am here.” She ran.', clips)),
                         {"a": [True], "b": [True, True, True, False, False]})
        clips = [dict(id="a", text="continuedi see.")]
        self.assertEqual(dict(restore('continued—“I see.”', clips)), {"a": [False, True]})
        with self.assertRaises(ValueError):
            list(restore("Unrelated.", clips))

    def test_mask_and_bounds(self):
        import torch
        from inference.models.reading_dialogue import Dialogue, WIDTH, adjust
        model = Dialogue(16, 2).eval()
        padded = torch.randn(2, 5, WIDTH+769)
        valid = torch.arange(5)[None] < torch.tensor([[3], [5]])
        scores = torch.tensor([[0., .9, -.9]]*8)
        config = dict(width=16, depth=2, states=[model.state_dict()])
        text = 'One “two three.” “Four” five six seven eight.'
        with torch.no_grad():
            torch.testing.assert_close(adjust(text, padded, valid, scores, config), scores)
            model.out.bias.copy_(torch.tensor([1., 2., -2.]))
            output = adjust(text, padded, valid, scores, config)
            torch.testing.assert_close(output[[0, 4, 5, 6, 7]], scores[[0, 4, 5, 6, 7]])
            self.assertTrue((output[1:4, 0] > 0).all())
            self.assertTrue((output[1:4, 1:].abs() == 1).all())
            padded[~valid] = 100
            torch.testing.assert_close(output, adjust(text, padded, valid, scores, config))
            with self.assertRaises(ValueError):
                adjust('Too short.', padded, valid, scores, config)

    def test_supervision(self):
        import torch
        from training.fit.dialogue_trials import loss
        rows = torch.full((1, 6, 11), 3.)
        rows[:, 4:, 10] = 0
        out = torch.full((1, 6, 3), .25, requires_grad=True)
        value, stats = loss(rows, out, 1.)
        value.backward()
        self.assertTrue(stats.isfinite().all())
        self.assertTrue(out.grad[:, :4].abs().sum() > 0)
        self.assertFalse(out.grad[:, 4:].any())

    def test_reporting_clause(self):
        from inference.models.reading_dialogue import tags
        self.assertEqual(tags('“Gone?” she asked, looking away.'), [True, False])
        self.assertEqual(tags('"Why?" I replied.'), [True])
        self.assertEqual(tags('No! he shouted.'), [False])
        self.assertEqual(tags('“No! He shouted again.”'), [False])
        self.assertEqual(tags('“Go!” she ran.'), [False])
        self.assertEqual(tags('Can we?” he asked.', True), [True])

    def test_fragmented_tag(self):
        from io import BytesIO
        from inference.playback.reading_stream import sentences

        class Fragments(BytesIO):
            def read1(self, n):
                return self.read(1)
        text = '“What?” she asked. “Run!” he shouted, waving. “Which?”\nThey ran.'
        expected = ['“What?” she asked.', '“Run!” he shouted, waving.', '“Which?”', 'They ran.']
        for stream in (BytesIO, Fragments):
            self.assertEqual(list(sentences(stream(text.encode()), tag_gaps=True)), expected)
