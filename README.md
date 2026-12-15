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

Run `python cori.py --list` for the installed methods. Omit the method
for the local default, or select one explicitly.

| Method | Distinction |
|---|---|
| `vocos-anchor` (default) | Adapted Vocos magnitude projection with spectral anchoring and learned word pitch |
| `vits-piper` | End-to-end Piper VITS, listener-selected full-1042 at length scale 1.18 on CPU |
| `vocos-quote-carry` | Vocos with learned turn pitch carried through continued speech |
| `hifigan-inverted` | HiFi-GAN with learned reporting levels, including verb-first attribution. Same weights as `coreml-complete-preview` |
| `hifigan-quote-timing` | HiFi-GAN with additional learned pauses inside quotations |

~~~sh
python cori.py hifigan-inverted "The sea was quiet."
python -m experiments.evaluation.compare_readers '“Wait for me,” she called. “I have the tickets.”' local/comparison
~~~

Listen to `comparison.wav` before opening `key.json`. See
[rebuilding and comparing readers](docs/readers.md) for checkpoint
provenance, installation, timing and the original Core ML release.

- [Inference](inference/) contains the client, model definitions and playback.
- [Training](docs/control-lab.md) covers corpus preparation, fitting and export.
- [Experiments](experiments/) contains research tools, protocols and results.

Future research will explore deriving synthesizer parameters and MIDI from
the learned speech representation.

Code is [GPL-3.0-only](LICENSE). Models and recordings retain their own terms.
