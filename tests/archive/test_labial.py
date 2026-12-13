# SPDX-License-Identifier: GPL-3.0-only

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.archive.bank import RATE
from inference.frontend.labial import expand
from experiments.archive.labial_cover import choices
from inference.frontend.lexicon import read_lexicon


class LabialTests(unittest.TestCase):
    def lexicon(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"pronunciation-rules.json").write_text(
                '{"derive":true,"aliases":{"kwik":"quick","two":"quick"}}')
            path = root/"pronunciation.dict"
            path.write_text("""quick 0.6 cʷ ɪ k
quick 0.6 k ɪ k
quiet 0.9 kʷ aj ɪ ʔ
two 0.1 tʷ ʉː
two 0.9 tʰ ʉː
queue kʰ j ʉː
equal iː kʷ ɫ̩
language l a ɲ ɟʷ ɪ dʒ
""")
            return read_lexicon(path)

    def test_weighted_selection_and_context(self):
        lex = self.lexicon()
        self.assertEqual(lex["quick"],("k","ɪ","k"))
        self.assertEqual(expand("quick",lex["quick"],lex),("k","w","ɪ","k"))
        self.assertEqual(expand("quiet",("k","aj","t"),lex),("k","w","aj","t"))
        self.assertEqual(expand("quick",("k","w","ɪ","k"),lex),("k","w","ɪ","k"))
        self.assertEqual(expand("equal",lex["equal"],lex),("iː","k","w","ə","l"))
        for word in ("two","queue"):
            self.assertEqual(expand(word,lex[word],lex),lex[word])

    def test_no_new_silence_for_missing_release(self):
        lex = self.lexicon()
        phones = lex["quick"]
        self.assertEqual(expand("quick",phones,lex,{("w","ɪ")}),phones)
        for keys in ({("k","w"),("w","ɪ")},{("k","w","ɪ")}):
            self.assertEqual(expand("quick",phones,lex,keys),("k","w","ɪ","k"))

    def test_alias_and_inflection(self):
        lex = self.lexicon()
        lex.expand(["quickly","languages","unequal"])
        for word,index in (("kwik",1),("quickly",1),("languages",4),("unequal",4)):
            self.assertEqual(expand(word,lex[word],lex)[index],"w")

    def test_reject_reserved_before_opening_grid(self):
        with self.assertRaises(ValueError):
            choices(Path("."),[dict(track=6,role="inventory")])

    def test_only_word_internal_releases(self):
        row = dict(role="inventory",track=1,offset_seconds=2,id="a",anchor_coverage=1)
        phones = [(0,.12,"cʷ"),(.12,.2,"ɪ"),(.2,.29,"tʷ"),(.29,.4,"ɛ")]
        with patch('experiments.archive.labial_cover.read_tier',side_effect=[phones,[(0,.29,"first"),(.29,.4,"end")]]):
            pool = choices(Path("."),[row])
        self.assertEqual(list(pool),[("k","w","ɪ")])
        unit, = next(iter(pool.values()))
        self.assertGreater(unit.start,2*RATE)
        self.assertLess(unit.start,unit.start+unit.anchors[0])
        self.assertLess(unit.start+unit.anchors[0],unit.stop)


class ConcurrentCalibrationTests(unittest.TestCase):
    def test_g2p_extraction_is_private(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.archive.speech import prepare_lexicon
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"pretrained_models").mkdir()
            dictionary = root/"pronunciation.dict"
            dictionary.write_text("the d ə\n")
            workspaces = []
            def generate(command,*,env,**kwargs):
                scratch = Path(env["MFA_ROOT_DIR"])
                self.assertNotEqual(scratch,root)
                self.assertEqual((scratch/"pretrained_models").resolve(),root/"pretrained_models")
                workspaces.append(scratch)
                Path(command[4]).write_text("quibble cʷ ɪ b ə l\n")
            with patch.dict("os.environ",MFA_ROOT_DIR=str(root)),patch("subprocess.run",generate):
                for _ in range(2):
                    lexicon = prepare_lexicon("the quibble",dictionary,"english_uk_mfa")
                    self.assertEqual(lexicon.rounded["quibble"],(0,))
            self.assertEqual(len(set(workspaces)),2)
            self.assertTrue(all(not p.exists() for p in workspaces))
