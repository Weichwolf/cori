# Cori

Cori is a private research project for British English speech at audiobook quality.
The aim is to make new readings nearly indistinguishable from Cori Samuel’s
LibriVox recordings. The current priority is fully neural single-speaker TTS.
The text model learns Cori's reading from the four books. A
[context model](docs/neural-context.md) chooses between pronunciations of
17 ambiguous words, including read, live and wind. A [learned vowel
correction](docs/neural-detail.md) separates side from said. [Phone context](docs/neural-contrast.md)
separates kite from quite and thin from thing. Two
[phrase models](docs/neural-melody.md) predict the pitch contour together.
[Four learned gains](docs/neural-contour.md) adjust pitch movement at different
time scales. Four [sentence Transformers](docs/neural-sentence-pitch.md)
adjust pitch within each word. The [pause models](docs/neural-breaths.md) predict multiple
pauses inside unpunctuated clauses. Two [word ending models](docs/neural-cadence.md)
adjust pitch and level before internal pauses. A [sentence context model](docs/neural-punctuation.md)
predicts comma durations and [pauses before reporting clauses](docs/neural-dialogue.md)
after quoted questions and exclamations. The [reporting voice model](docs/neural-relative.md)
learns how much quieter to read “she asked” after direct speech. A separate
[model for inverted word order](docs/neural-reactions.md) handles “said the driver” and “said he”.
A [phone timing model](docs/neural-segments.md)
uses word stress and sentence context to adjust the duration of each sound.
A frozen neural vocoder
converts its predicted spectrogram into a waveform. A small [pause decoder](docs/neural-air.md)
trained on Cori supplies the sound between speech segments in long gaps.

See the [neural lab, setup and experiment matrix](docs/control-lab.md).
With the selected local model, UK dictionary, [stress file](docs/neural-segments.md#setup) and
[local BERT files](docs/neural-semantics.md#local-setup), run

```sh
python cori.py --list
python cori.py "The sea was quiet."
python cori.py "Did it open on your phone?" -o local/phone.wav
printf 'The sea was quiet.\n\nWhere was everyone?\n' | python cori.py --stream -o local/story.wav
```

The default engine is `neural` for playback, WAV files and streaming.
The [complete Core ML release guide](docs/coreml-complete.md) covers offline
playback through the same CLI on macOS, Linux CUDA and CPU.
The explicit form `python cori.py neural "The sea was quiet."` still works.
A single positional argument is the text, even if it matches an engine name.

A blank line after a sentence requests a [learned paragraph pause](docs/neural-paragraphs.md)
in both full and streamed readings. After an [unpunctuated heading](docs/neural-phrasing.md),
one blank line requests 0.90 seconds and two or more request 2.37 seconds.
Streaming reads UTF-8 sentences from stdin. Omit `-o` for terminal playback
or pipe stdout as mono 22050 Hz signed little-endian PCM16.
See [streaming and sentence training](docs/neural-stream.md) for latency,
input boundaries and listening results.

Use `--vocoder vocos` with the [optional local waveform decoder](docs/neural-vocoder-alternatives.md#playback)
for both WAV output and streaming. HiFi-GAN is the baseline.

See the [aligned neural speech results](docs/neural-timing.md) for pitch, word
durations and listening comparisons.

## Earlier research

See the [corpus handoff](docs/handoff.md), [bank rebuild](docs/bank-rebuild.md),
[CUDA comparison](docs/gpu-synth.md), [text decoder](docs/decoder.md),
[joint experiments](docs/joint.md), [vowel motion](docs/holds.md), [word timing](docs/rhythm.md),
[joint audio search](docs/voice-search.md), [pitch feedback](docs/melody-search.md),
[lateral articulation](docs/laterals.md), [dental stops](docs/dental.md),
[vowel register](docs/vowel-register.md), [pause placement](docs/pause-placement.md),
[rounded stops](docs/labial.md), [word contrast](docs/word-contrast.md),
[pitch correction](docs/wheel-residual.md), [vowel filtering](docs/bend-filter.md),
[source pitch at joins](docs/edge-register.md), [bend-specific samples](docs/bend-variants.md),
[sample selection for high notes](docs/pitch-reach.md) and [timing before commas](docs/boundary-time.md).
The Python reference runs on CPU.
The GPU training tools use PyTorch and Triton. Audiobook listening
qualification remains open. Recordings and playable banks stay local.

## Historical MIDI baseline

1. **Text → MIDI** predicts pronunciation, timing, pitch and dynamics from bounded
   text context. It selects reusable sample regions and writes notes, pitch bend
   and controls to a Standard MIDI File or an incremental MIDI stream.
2. **MIDI → speech** reads the performance with one shared sample bank and patch.
   The Python reference implements interpolation, looped vowels, articulation,
   a shared pitch wheel and filter controls. At 44.1 kHz and 120 BPM, 22,050 PPQ
   maps one tick to one audio frame.
3. **Training** alternates between text-model updates, discrete sample search
   and synthesizer parameter optimization. The reference renderer remains the
   final check after quantization. A neural decoder in playback would defeat the
   hardware objective.

## Historical baseline quick test

Use Python 3.13, NumPy and SciPy. Run from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s sounds/speech
python tools/check_reference.py
```

The tests and metadata check work without downloads of speech assets.
The files in [reference/](reference/) contain the phaseprotect region map,
compiler parameters, SHA-256 checksums and historical metrics. They cannot play
audio by themselves. For a local bank including its dictionaries and PCM, run

```sh
bank=local/cori-speech/phaseprotect
python tools/check_reference.py --bank "$bank"
python sounds/speech/speech.py --bank "$bank" --midi local/line.mid \
    --wav local/line.wav "The sea was quiet."
python sounds/speech/speech.py --bank "$bank" --from-midi local/line.mid --wav local/replay.wav
cmp local/line.wav local/replay.wav
printf 'The sea was quiet.\n' | python sounds/speech/speech.py --bank "$bank" --stream
```

The stream emits JSON lines carrying MIDI bytes and absolute frame offsets.
Use espeak-ng for missing live pronunciations and MFA UK G2P for offline
unknown words. Playback does not need either pronunciation tool.

## Historical benchmark

The protected phase search reduced median pitch jumps on 133 matched
evaluation joins from 20.47 to 18.44 cents. Cori measured 9.68 cents.
The original heldwide65 bank still has slightly better whole-word results.
Neither version passes the listening requirement.

| Twelve frozen Frankenstein excerpts | heldwide65 | phaseprotect | V1 target |
| --- | ---: | ---: | ---: |
| Median gain-adjusted word log-mel distance | 6.05 dB | 6.07 dB | ≤ 6.5 dB |
| Median voiced F0 error | 97.56 cents | 98.95 cents | ≤ 180 cents |
| Median absolute word duration error | 30 ms | 30 ms | ≤ 40 ms |
| Comparable voiced frames | 85.18% | 85.35% | report |
| New gaps over 35 ms | 1 | 1 | report |
| Storage including headers, alignment and metadata | 29,994,891 B | 29,994,936 B | < 30,000,000 B |

Keep all source audio, derived PCM, device assets and listening comparisons local.
The [research notes](docs/experiments.md) retain earlier findings and failed
approaches. Use the [issues](https://github.com/Weichwolf/cori/issues) for active work.

## Provenance

Python tooling is GPL-3.0-only. See [LICENSE](LICENSE). The port originates
from the working tree of Weichwolf/blofeld-src at 32edfdef and subsequent
unpublished speech research. The MIDI writer uses the original project’s
SMF and VLQ helpers. Device profile installation and old recognition-based
qualification are outside this Python reference. Third-party tools, downloaded
models, books and recordings retain their own terms.
