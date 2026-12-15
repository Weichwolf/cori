# Rebuilding and comparing Cori readers

Retain a method when it contributes a useful listening result, a
distinct capability or a reproducible comparison point. Keep its recipe,
source hashes, pinned inputs, evaluation protocol and evidence. There
is no numerical quota. Prefer the faster method when speech quality
is comparable. Preserve historical reports as records of the commands
and model names at their original revisions.

## Selection

[The CPU comparison](../experiments/reports/neural-reader-comparison.md)
gave a real-time factor of .169 for Vocos Anchor and 1.481 for the
previous HiFi-GAN default. Listening gave no consistent preference.
[New mixed paragraphs](../experiments/reports/neural-turn-contours.md)
also favour Anchor on pooled pitch and log mel. This is a practical
default choice with limited listening evidence. At selection, user votes were still
pending. The [later listener feedback](../experiments/reports/neural-voice-naturalness.md) favoured Anchor on the lift. Preserve the [quote continuation](../experiments/reports/neural-quote-carry.md)
method for its improvement in the pitch of the second quotation, despite
inconsistent pitch jumps. Preserve both HiFi-GAN methods to isolate
[quote timing](../experiments/reports/neural-continuous-periods.md)
and compare with the tagged release.

## Rebuild

Run from the repository root. The output directory must be new.
The installer checks every selected SHA-256 before replacing any reader.

~~~sh
. local/env.sh
python -m training.export.rebuild_readers local/rebuild
python -m training.export.rebuild_readers local/rebuild --verify-only --install
python cori.py --list
~~~

The tested environment used Python 3.13.5, PyTorch 2.11.0+cu128,
NumPy 2.5.5 and an RTX 3060. The rebuild reproduced all selected
checkpoint bytes here. Different platforms or versions may change
training or serialization. This is a refit from prepared inventory
and earlier models. It does not repeat the entire corpus build or
base training. The rebuild needs the following local inputs.

* The [source checksums](../training/export/rebuild_readers.py) cover
  the cadence ending model, upper-band seed 573, Intervals word pitch
  and the frozen seven-book controls and targets. Keep these files,
  the four-book dash-joins inventory including audio and controls,
  `local/relative-train`, and catalogue inventories for Moving Picture
  Girls, Secret Agent v2 and Seacole. Keep the original text,
  pronunciation and decoder assets including the [Vocos dependencies](../experiments/reports/neural-vocoder-alternatives.md).
* Refit [verb-first attribution](../experiments/reports/neural-reactions.md)
  from the cadence model at seeds 521–524. This yields
  `hifigan-inverted`. Fit [quoted periods](../experiments/reports/neural-quoted-periods.md)
  at seeds 1211–1213, then attach the continuous quiet configuration
  for `hifigan-quote-timing`.
* Compose the [upper-band and Intervals models](../experiments/reports/neural-combined-readers.md)
  with the rebuilt Inverted parent for validation. Refit the
  [magnitude projection](../experiments/reports/neural-vocos-band-anchor.md)
  with weight .35 and seed 853 for 1,200 updates. Attach the same quiet
  quote timing for `vocos-anchor`.
* Refit the [seven-book turn model](../experiments/reports/neural-restored-turns.md)
  at seeds 1111–1113 on the pinned inventory cache. Enable continuation
  for `vocos-quote-carry`. The cached features predate later pronunciation
  repairs. Regenerating them with a different frontend changes the trial.

## Listen

~~~sh
. local/env.sh
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.compare_readers \
  '“We must go,” she said. “The train is leaving.”' local/compare \
  --methods vocos-anchor hifigan-inverted
~~~

Omit `--methods` to include all selected methods. Use `--models local/rebuild`
to test a new build without installation. The command runs each reader
in a separate process, matches active levels, applies a common peak
limit and writes the shuffled WAVs and their concatenation.
`key.json` records the prompt, checkpoint hashes, shuffle seed, clip
durations and wall times including startup. Repeat with `--seed` and
the same ordered method list. A single cold run is a rough timing check.

## Core ML preview

The former `coreml-complete-preview` release used commit `d311a5f`. Its manifest
identifies the [same reader weights](../inference/readers.py) as
`hifigan-inverted`. A current CLI comparison uses the current frontend
for all methods. The archived CLI includes the historical frontend.
Run the following in this checkout to verify the local preview and
exercise its original CPU implementation.

~~~sh
. local/env.sh
python cori.py --bundle local/coreml-complete/bundle --verify-bundle
python local/coreml-complete/cori-coreml/cori.py --backend cpu "The sea was quiet." -o "$PWD/local/preview.wav"
~~~

Core ML is an execution backend. Native execution requires compatible
macOS hardware. Explicit bundle and Core ML requests use HiFi-GAN.

For “Wait for me,” she called. “I have the tickets.” the archived CPU
CLI, current bundle backend, direct WAV output and stdin rendering with
`hifigan-inverted` all gave the same WAV SHA-256,
`d963833b3a2763932d63e7894ff04aaa90d683a6d17a97214943393e3bc9a7cf`.
This checks a single prompt. Later frontend fixes can change other
sentences. The archived CLI file also matched the tagged source.

## Piper VITS

Use `python cori.py vits-piper "The sea was quiet."` or pipe English
text into `python cori.py vits-piper --stream -o local/example.wav`.
The CPU reader uses the [Piper environment](../experiments/reports/neural-vits-pilot.md#environment-and-fitting)
under local/vits-piper/deps and the full-1042 ONNX and JSON assets
from the [inventory replication](../experiments/reports/neural-vits-inventory-replication.md).
It verifies both hashes before loading the listener's version.
Use length scale 1.18, sentence gap 0.4 s and zero latent and duration
noise. These settings reproduced all four listening-page input WAVs
byte for byte on the training host. The client buffers up to a sentence
or a 48-word window. It uses Piper's British phonemizer. A custom
`--models` folder supplies vits-piper.onnx and vits-piper.onnx.json.
The Core ML bundle and PyTorch reader rebuild remain separate.
