# SPDX-License-Identifier: GPL-3.0-only
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch
import wave

from inference.cli import main, parse_args, play_bundle


class CoriCliTest(unittest.TestCase):
    def test_default(self):
        for text in ("Good morning.", "pulse"):
            _, args = parse_args([text])
            self.assertEqual((args.engine, args.text), ("vocos-anchor", text))

    @patch('inference.cli.read_lexicon')
    @patch('inference.cli.torch.load', return_value={"kind": "reading", "vocoder": "vocos"})
    def test_text_plays_each_block_as_it_arrives(self, _load, _lexicon):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "vocos-anchor.pt").touch()
            argv = ["cori.py", "--models", folder, "Hello."]
            with patch("sys.argv", argv), patch.dict("os.environ"), \
                    patch('inference.playback.reading_stream.shutil.which', return_value="paplay"), \
                    patch('inference.playback.reading_stream.subprocess.Popen') as player, redirect_stdout(StringIO()) as stdout:
                process = player.return_value.__enter__.return_value
                process.returncode = 0

                def blocks(source, *_args, **_kwargs):
                    self.assertEqual(source.read(), b"Hello.")
                    yield b"\x01\x00"
                    process.stdin.write.assert_called_once_with(b"\x01\x00")
                    yield b"\x02\x00"

                with patch('inference.cli.stream_audio', side_effect=blocks):
                    main()
                self.assertEqual(process.stdin.write.call_args_list, [call(b"\x01\x00"), call(b"\x02\x00")])
                self.assertEqual(stdout.getvalue(), "")

    def test_wav(self):
        _, args = parse_args(["Hello.", "-o", "sample.wav"])
        self.assertEqual((args.engine, args.output), ("vocos-anchor", Path("sample.wav")))

    @patch('inference.cli.read_lexicon')
    @patch('inference.cli.torch.load', return_value={"kind": "reading"})
    def test_preview_checkpoint_saves_the_stream_to_wav(self, _load, _lexicon):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "hifigan-inverted.pt").touch()
            output = Path(folder, "sample.wav")
            argv = ["cori.py", "hifigan-inverted", "--models", folder, "Hello.", "-o", str(output)]
            pcm = b"\x01\x00\x02\x00"
            with patch("sys.argv", argv), patch.dict("os.environ"), redirect_stdout(StringIO()), \
                    patch('inference.cli.stream_audio', return_value=iter([pcm])):
                main()
            with wave.open(str(output)) as saved:
                self.assertEqual(saved.readframes(saved.getnframes()), pcm)

    def test_explicit(self):
        for engine in ("hifigan-quote-timing", "vocos-anchor", "vocos-quote-carry", "frames", "attention"):
            _, args = parse_args([engine, "Hello."])
            self.assertEqual((args.engine, args.text), (engine, "Hello."))

    def test_stdin(self):
        for argv, engine in ((["--stream"], "vocos-anchor"), (["attention", "--stream"], "attention"),
                             (["vocos-quote-carry", "--stream"], "vocos-quote-carry")):
            _, args = parse_args(argv)
            self.assertEqual((args.engine, args.text, args.stream), (engine, None, True))

    def test_optional_vocoder(self):
        for argv in (["Hello."], ["--stream"]):
            _, args = parse_args([*argv, "--vocoder", "vocos"])
            self.assertEqual((args.engine, args.vocoder), ("vocos-anchor", "vocos"))

    @patch('inference.cli.read_lexicon')
    @patch('inference.backends.reading_bundle.Bundle')
    def test_bundle_plays_text_as_blocks_arrive(self, bundle, _lexicon):
        bundle.return_value.assets = Path("assets")
        bundle.return_value.reader.return_value = ("cpu", {}, None)
        _, args = parse_args(["Hello."])
        with patch('inference.playback.reading_stream.shutil.which', return_value="paplay"), \
                patch('inference.playback.reading_stream.subprocess.Popen') as player, redirect_stdout(StringIO()) as stdout:
            process = player.return_value.__enter__.return_value
            process.returncode = 0

            def blocks(source, *_args, **_kwargs):
                self.assertEqual(source.read(), b"Hello.")
                yield b"\x01\x00"
                process.stdin.write.assert_called_once_with(b"\x01\x00")
                yield b"\x02\x00"

            with patch('inference.cli.stream_audio', side_effect=blocks):
                play_bundle(args, Path("bundle"))
            self.assertEqual(process.stdin.write.call_args_list, [call(b"\x01\x00"), call(b"\x02\x00")])
            self.assertEqual(stdout.getvalue(), "")

    @patch('inference.cli.read_lexicon')
    @patch('inference.backends.reading_bundle.Bundle')
    def test_bundle_raw_output_contains_only_pcm(self, bundle, _lexicon):
        bundle.return_value.assets = Path("assets")
        bundle.return_value.reader.return_value = ("cpu", {}, None)
        _, args = parse_args(["Hello.", "-o", "-"])
        pcm = b"\x01\x00\x02\x00"
        with TextIOWrapper(BytesIO(), encoding="utf-8") as stdout, redirect_stdout(stdout), \
                patch('inference.cli.stream_audio', return_value=iter([pcm])):
            play_bundle(args, Path("bundle"))
            stdout.flush()
            self.assertEqual(stdout.buffer.getvalue(), pcm)

    def test_invalid(self):
        for argv in ([], ["neural", "Hi."], ["neural-fast", "Hi."], ["vocos-quote-carry", "Hi.", "--vocoder", "hifi"],
                     ["vocos-quote-carry", "Hi.", "--coreml", "x"], ["missing", "Hi."], ["pulse", "--stream"], ["Hello.", "--stream"],
                     ["Hello.", "--controls", "controls.npz"], ["pulse", "Hi.", "--vocoder", "vocos"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(argv)
