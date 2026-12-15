# Cori

Cori is an offline, single-speaker neural text-to-speech system for British
English, trained on Cori Samuel’s LibriVox readings.

## Debian 13 on amd64

Download [cori_0.1.0_amd64.deb](https://github.com/Weichwolf/cori/releases/download/v0.1.0/cori_0.1.0_amd64.deb)
and run these commands in the download directory.

```sh
sudo apt install ./cori_0.1.0_amd64.deb
cori "The sea was quiet."
cori "The sea was quiet." -o narration.wav
cori < chapter.txt
```

The package includes the [epoch 36 Piper VITS voice](experiments/reports/neural-vits-long.md)
and runs on the CPU. After installation it works offline. Use `cori --help`
for options, `man cori` for examples and `cori --version` to identify the
voice. See [Debian build instructions](debian/README.source).

## Research checkout

```sh
python cori.py "The sea was quiet."
python cori.py "The sea was quiet." -o narration.wav
```

The first command plays live. Use `--stream` to read from stdin. The [archived Core ML build](docs/coreml-complete.md) supports Core ML, CUDA and CPU.

Run `python cori.py --list` for the installed methods. Omit the method
for the local default, or select one explicitly.

| Method | Distinction |
|---|---|
| `vocos-anchor` (default) | Adapted Vocos magnitude projection with spectral anchoring and learned word pitch |
| `vits-piper` | End-to-end Piper VITS, listener-selected full-1042 at length scale 1.18 on CPU |
| `vocos-quote-carry` | Vocos with learned turn pitch carried through continued speech |
| `hifigan-inverted` | HiFi-GAN with learned reporting levels, including verb-first attribution. Same weights as the former Core ML preview |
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
