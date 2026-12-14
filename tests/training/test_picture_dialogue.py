# SPDX-License-Identifier: GPL-3.0-only

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("vosk"), "Optional corpus locator")
class PictureDialogueTest(unittest.TestCase):
    def test_chapters_and_advertisements(self):
        from training.corpus.prepare_willows import CHAPTERS, picture_sections

        numbers = (*CHAPTERS, "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX",
                   "XXI", "XXII", "XXIII", "XXIV", "XXV")
        book = "Front matter\n"+"".join(f'CHAPTER {i}\n\nTITLE\n\n"Stop--now!"\n' for i in numbers)
        self.assertEqual(picture_sections(book+"\nTHE END\nAds"), ['"Stop — now!"']*25)
        with self.assertRaises(ValueError):
            picture_sections(book)
        with self.assertRaises(ValueError):
            picture_sections(book.replace("CHAPTER II\n", "CHAPTER III\n")+"\nTHE END\n")

    def test_track_identity(self):
        from training.corpus.fetch_catalogue_book import matches_section

        section = dict(section_number="8", title='08 - "Pay Your Rent, or——"', playtime="575")
        entry = dict(track="15", name="movingpicturegirls_08_hope.mp3", length="574.98",
                     title="08 - 'Pay Your Rent, or...'")
        self.assertTrue(matches_section("moving-pictures", section, entry))
        for key, value in (("track", "08"), ("name", "movingpicturegirls_09_hope.mp3"),
                           ("title", "08 - Something else"), ("length", "585")):
            self.assertFalse(matches_section("moving-pictures", section, {**entry, key: value}))
        self.assertFalse(matches_section("seacole", section, entry))

    def test_paragraph_reset_and_mid_speech_cut(self):
        from training.corpus.catalogue_dialogue import window
        from inference.models.reading_dialogue import quoted

        source = '"come now. wait here," she said.\n\n"please listen.\n\n"good bye," he said.\n\n"hello."'
        start = source.index("wait")
        cut = source[start:source.index("hello")]
        words = window(source, start, cut)
        self.assertEqual(quoted(words), ([True, True, False, False, True, True, True, True, False, False], False))
        with self.assertRaises(ValueError):
            window(source, start+1, cut)

    def test_offset_keeps_repeated_text_distinct(self):
        from training.corpus.prepare_corpus import spans
        from training.corpus.catalogue_dialogue import window

        source = 'wait here please. "wait here please."'
        heard = [dict(word=w, start=i*3, end=i*3+1) for i, w in enumerate("wait here please".split()*2)]
        cuts = list(spans(source, heard, bounded=True, with_offset=True))
        self.assertEqual([window(source, offset, text) for _, _, text, _, offset in cuts],
                         ["wait here please.", '"wait here please."'])
