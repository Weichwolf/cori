# Cori

Cori is an offline, single-speaker neural text-to-speech system for British
English, trained on Cori Samuel’s LibriVox readings. It predicts pronunciation,
timing, prosody and a mel spectrogram, then generates 22.05 kHz mono audio with
a neural vocoder. The goal is natural audiobook narration.

```sh
python cori.py "The sea was quiet."
python cori.py "The sea was quiet." -o narration.wav
```

The first command plays live. Use `--stream` to read from stdin. The [offline
release](docs/coreml-complete.md) supports Core ML, CUDA and CPU.

For faster CPU playback with the optional [Vocos reader](experiments/reports/neural-reader-comparison.md),
run `python cori.py neural-fast "The sea was quiet."`. This requires its
own local checkpoint and decoder assets. Use `python cori.py --list`
to check which checkpoints are installed.

- [Inference](inference/) contains the client, model definitions and playback.
- [Training](docs/control-lab.md) covers corpus preparation, fitting and export.
- [Experiments](experiments/) contains research tools, protocols and results.

Future research will explore deriving synthesizer parameters and MIDI from
the learned speech representation.

Code is [GPL-3.0-only](LICENSE). Models and recordings retain their own terms.
