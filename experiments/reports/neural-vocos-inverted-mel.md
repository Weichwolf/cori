# Mel supervision optimized through Vocos

The [reader-conditioned projection](neural-vocos-reader-conditioning.md)
improved voiced harmonicity while slightly increasing spectral error.
[Early Mel conditioning](neural-mel-scales-waveform.md) preserved the
parent more closely under waveform supervision and had negligible net
effect on reserved readings. This experiment measures how far the fixed
decoder can get with free Mel inputs, then trains a small conditioner
to approximate that correction for predicted speech.

## Inventory reconstruction and student inputs

Reuse the chapter-separated `retime_freeze` inventory selection and the
90–650 frame range from the earlier projection work. The resulting 191
fitting passages and 52 internal passages use the original 22.05 kHz
samples decoded from the audited four-book inventory. At the same native
Vocos frame centres compute the spectrum of the recording and the Mel
predictions of the [anchor .35 seed 853 reader](neural-vocos-band-anchor.md).
This stage provides aligned phones, recorded F0 and voicing, and
recorded Mel-derived energy to the acoustic reader. The fixed decoder
includes the selected magnitude projection.

On each passage optimize an independent additive Mel correction for
60 updates with AdamW at .08. Cap the correction at 1.5 natural-log
amplitude units and taper it to zero on low-level frames. The objective
combines level-adjusted log-Mel MAE, .25 times log magnitude MAE below
7.5 kHz, .12 times harmonic balance error, .12 times absolute level
offset and .018 times mean squared correction. Compute harmonic targets
on reliable voiced frames. Invert both predicted and recorded inputs
on internal passages to separate the effect of the starting input
and the decoder. Internal passages supply reconstruction diagnostics
and checkpoint selection.

Fit three adapters with the same width 96, two kernel-five convolutions,
a zero-initialized output projection and 92,432 trainable parameters.
All approaches see the same aligned prediction as input. The recorded
conditioner predicts the native Mel analysis of the recording, the
inverted conditioner predicts the freely optimized Mel, and the
waveform conditioner uses the decoder loss with .2 times the ordinary
Mel supervision. Fit both seeds 881 and 882 for 400 updates at .0006,
using batches of six passages and .045 squared deviation from the parent
Mel. Choose among steps 75, 200 and 400 on the shared reconstruction
objective. Runtime adds four context frames to each side of the Vocos
halo for the optional learned conditioner.

## Reconstruction results

All errors in this table are in natural-log units. Shape and spectrum
remove one average level offset per passage. Balance measures harmonic
relative to other energy, averaged across reliable voiced bands. The
same renderer and analysis apply to all rows.

| Internal input | Mel shape MAE | Log magnitude MAE | Harmonic balance MAE | Level offset |
| --- | ---: | ---: | ---: | ---: |
| Aligned prediction | .49218 | .56072 | .31968 | .06458 |
| Aligned prediction inverted for 20 steps | .25419 | .39955 | .09484 | .00378 |
| Aligned prediction inverted for 60 steps | .14739 | .34245 | .04488 | .00167 |
| Recorded Mel | .19082 | .38932 | .15934 | .02292 |
| Recorded Mel inverted for 60 steps | .09913 | .31653 | .02770 | .00140 |
| Recorded conditioner, seed 881 / 882 | .48982 / .48959 | .55455 / .55496 | .29753 / .29826 | .05641 / .05493 |
| Inverted conditioner, seed 881 / 882 | .49307 / .49090 | .56858 / .56601 | .29937 / .29617 | .12979 / .11918 |
| Waveform conditioner, seed 881 / 882 | .48827 / .48750 | .55687 / .55630 | .31814 / .31855 | .04575 / .04866 |

Free inversion improves aligned reconstruction below the level of an
ordinary recorded Mel input. Its corrections use the passage recording.
The student networks recover little of the gain. In particular, the
inverted student's level offset is higher than the parent's for both
seeds. The decoder has the capacity to reproduce much closer spectra
when its input carries the required acoustic information.

Preparing the inventory and performing the inversions took 130 s. The
recorded and inverted fits selected step 400 in 2.9–3.4 s each. Both
waveform fits selected step 200 and took 21.2–21.3 s each. Peak allocated
memory across the experiment was 726 MiB on an RTX 3060.

## Text-only playback

Choose ten [new Willows paragraphs](../protocols/willows-inverted-mel.json)
from the two reserved chapters. From each chapter take five passages of
55–180 words, excluding indices in earlier Willows protocols. Rank by
SHA-256 of `inverted-mel-v1:{chapter}:{index}`. Repeat the comparison on
the [earlier Scarlet Letter panel](../protocols/scarlet-letter-mel-waveform.json).
Freeze text-derived controls, envelopes and WAVs for all seven readers
before scoring either reference. The readers receive text alone.

The Willows edition is explicitly whispered in Cori's catalogue notes
and in the source MP3 album tags. Across ten passages and 1,054 words,
the reference supplies 53 measurable F0 points, with 35 common to all
readers. The parent modal reading has a median 10.607 dB Mel distance
from this whispered reference. Report these results separately from
voiced narration. The anchor .35 reader's checkpoint provenance names
Secret Agent as its added acoustic inventory. [LibriVox catalogue entry](https://librivox.org/the-wind-in-the-willows-by-kenneth-grahame-3/)

Before extracting a new voiced reference, select ten
[Seacole passages](../protocols/seacole-inverted-mel.json). Take the two
lowest hashes per reserved chapter 15–19, using the same string format,
word count bounds and prior-selection exclusions as Willows. Freeze
all seven text-only Seacole renders before matching the reference.

All 18 voiced passages align, with 964 Scarlet Letter words and
1,356 Seacole words. Text-derived controls and gain envelopes have the
same hashes across readers, including on the whispered panel. Word
duration medians are 25.37 ms on Scarlet Letter and 20.84 ms on Seacole.
The rendered PCM stays below the output limiter in every passage.

| Voiced panel and metric | Parent | Recorded 881 / 882 | Inverted 881 / 882 | Waveform 881 / 882 |
| --- | ---: | ---: | ---: | ---: |
| Scarlet Letter word Mel, dB | 5.560 | 5.705 / 5.713 | 5.687 / 5.707 | 5.674 / 5.649 |
| Scarlet Letter F0 error, cents | 107.56 | 108.92 / 107.56 | 107.56 / 107.56 | 106.57 / 107.56 |
| Scarlet Letter strongly voiced HNR error, dB | 3.512 | 3.344 / 3.331 | 3.359 / 3.417 | 3.504 / 3.421 |
| Seacole word Mel, dB | 5.337 | 5.394 / 5.399 | 5.392 / 5.403 | 5.382 / 5.371 |
| Seacole F0 error, cents | 95.67 | 97.56 / 96.20 | 96.20 / 95.67 | 96.74 / 95.94 |
| Seacole strongly voiced HNR error, dB | 3.765 | 3.711 / 3.737 | 3.696 / 3.664 | 3.996 / 3.777 |

These are pooled medians, including 2,220 and 3,211 shared strongly voiced
HNR points respectively. Equally weighted passage Mel errors increase
by .142, .149 and .080 dB on Scarlet Letter and .064, .076 and .034 dB
on Seacole, in recorded, inverted and waveform order. Average the
two seeds per passage. The paired passage bootstrap intervals for the
inverted approach are [+.120, +.179] and [+.059, +.091] dB from 10,000
draws with seed 881882. The inverted arm's intervals for mean passage
HNR change include zero on both books. The parent gives the lowest
word Mel errors on both panels.

Hold the reference-first comparisons around `626-036` and `715-009`,
the largest inverted spectral regressions in each voiced book. Use
two fresh English prompts to compare the inverted seed 881 reader
with the parent in the blind queue. The inversion candidate rendered
5.608 s on CPU with the first block at 3.553 s while stdin was open.
Fragmented input and one complete write matched byte for byte.
The audio interface omitted the sample offered for direct listening.

## Reproduction

```bash
. local/env.sh
r=local/vocos-inverted-mel
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
b=local/cori-speech/catalog-92/sources/wind-willows-v5
p=experiments/protocols/willows-inverted-mel.json
mkdir -p "$r"
python -m experiments.neural.vocos_inversion "$parent" "$r/fit"
models=(--model parent "$parent")
for mode in recorded inverted waveform; do
    for seed in 881 882; do
        label=$mode-$seed
        models+=(--model "$label" "$r/fit/$label.pt")
    done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/willows-frozen" \
    --edition willows --protocol "$p" "${models[@]}"

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/willows-frozen" "$r/willows-scored" \
    --edition willows --protocol "$p" --harmonics --whisper-model "$asr/small-en"
```

For the Scarlet Letter comparison, use edition `scarlet-letter`, the
Scarlet Letter protocol above and
`--aligned-reference local/mss-waveform/primary-scored` when scoring.

For the voiced Seacole replication, point `b` to the local Seacole
source, use `experiments/protocols/seacole-inverted-mel.json` and
select edition `seacole` in both commands.
