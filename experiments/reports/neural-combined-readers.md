# Combining word pitch and spectral decoder continuations

The [Intervals word pitch head](neural-book-balance.md) improved pitch on
held readings. The [upper-band acoustic reader](neural-spectral-targets.md)
improved spectral distance and retained the parent's harmonicity under
Vocos. Test whether these effects combine and whether they transfer to
the HiFi-GAN vocoder selected by the default CLI.

For each vocoder, render the parent, Intervals alone, the upper-band
decoder for seeds 573 and 574, and each upper-band decoder with the same
Intervals head. Compose the checkpoints by attaching only the learned
word accents. The composer checks the nested reader metadata and confirms
that the acoustic continuation changes only the conditioning projection,
acoustic blocks and mel head. The trained checkpoints and the word pitch
head come from the earlier studies.

## Evaluation

Choose 16 [new Scarlet Letter paragraphs](../protocols/scarlet-letter-combined-readers.json)
from source sections 2, 8 and 27, including the introduction, an interior
chapter and the conclusion. Hash eligible paragraph positions containing
25–165 words and use the first seven, three and six in the respective
sections. The pinned text totals 1,608 words. Check for exact twelve-word
runs in the fitting transcripts. Freeze all 12 renders per paragraph
before retrieving the references. Score the earlier [Secret Agent panel](../protocols/secret-agent-development.json)
as a within-book comparison. The [five fresh text cases](../protocols/modern-combined-readers.json)
include a three-paragraph passage with narration and dialogue.

Check exact equality of the phone controls and gains across vocoders and
decoder seeds. The Intervals arms differ from the other arms only in the
frame pitch residual. Use one set of reference alignments and restrict
pitch and harmonicity comparisons to shared voiced support across all
readers. Average the two acoustic seeds per passage for paired changes.
Compare the interaction by subtracting the two individual effects from
the joint effect. Treat passage bootstrap intervals as descriptive.

### Scarlet Letter results

Eleven paragraphs passed the anchor and alignment checks. Five of the
seven selected introductory paragraphs had unresolved audio endpoints.
The scored passages contain 1,007 words, 6,333 shared voiced points and
2,381 shared strongly harmonic points.

| Vocoder | Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | --- | ---: | ---: | ---: |
| HiFi-GAN | Parent | 5.748 | 101.271 | 3.665 |
| HiFi-GAN | Intervals | 5.731 | 95.673 | 3.685 |
| HiFi-GAN | Upper | 5.603 / 5.608 | 101.271 / 100.390 | 3.747 / 3.770 |
| HiFi-GAN | Combined | 5.589 / 5.584 | 94.886 / 94.886 | 3.750 / 3.759 |
| Vocos | Parent | 5.607 | 98.955 | 3.403 |
| Vocos | Intervals | 5.545 | 94.627 | 3.447 |
| Vocos | Upper | 5.481 / 5.479 | 98.955 / 98.955 | 3.535 / 3.501 |
| Vocos | Combined | 5.444 / 5.455 | 93.603 / 92.601 | 3.497 / 3.500 |

With HiFi-GAN the combination lowers mean passage word mel error by
.160 dB [−.172, −.145] and F0 error by 8.78 cents [−10.59, −7.00]
relative to the parent. With Vocos the respective changes are −.135 dB
[−.149, −.120] and −8.17 cents [−9.55, −6.79]. Mel and F0 interactions
are close to zero on both vocoders. Adding the pitch head to upper alone
lowers mean F0 error by 7.05 cents [−8.65, −5.53] with Vocos. Combined
HNR error changes by +.135 dB [+.032, +.235] on HiFi-GAN and +.045 dB
[−.097, +.183] on Vocos, relative to the parent on each vocoder.

Direction agreement across 1,463 clear local word contrasts is 87.08%
for the HiFi-GAN parent and 88.38% / 88.04% for the combination. Under
Vocos it is 87.70% for the parent and 88.11% / 88.24% for the combination.
The common word clock gives 23.47 ms median absolute duration error.
Across 996 word boundaries, median absolute gap error is zero and P90 is
60 ms. Two new gaps exceed 35 ms and twelve original gaps over 100 ms
are rendered at 35 ms or less.

### Secret Agent results

Six passages cover 442 words, 2,413 shared voiced points and 891 shared
strongly harmonic points. The table lists pooled medians. Acoustic reader
pairs follow seed order 573 and 574.

| Vocoder | Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | --- | ---: | ---: | ---: |
| HiFi-GAN | Parent | 5.826 | 122.256 | 3.911 |
| HiFi-GAN | Intervals | 5.847 | 122.834 | 4.200 |
| HiFi-GAN | Upper | 5.705 / 5.692 | 121.115 / 122.256 | 4.058 / 3.982 |
| HiFi-GAN | Combined | 5.710 / 5.716 | 122.834 / 122.256 | 4.306 / 4.292 |
| Vocos | Parent | 5.669 | 114.693 | 3.554 |
| Vocos | Intervals | 5.673 | 118.084 | 3.562 |
| Vocos | Upper | 5.595 / 5.577 | 114.693 / 114.189 | 3.587 / 3.582 |
| Vocos | Combined | 5.579 / 5.573 | 119.443 / 117.816 | 3.665 / 3.608 |

The combined reader lowers mean passage mel error by .107 dB with HiFi-GAN
and .087 dB with Vocos relative to the parent on the same vocoder. Relative
to upper, adding Intervals changes the mean paired F0 error by −1.47 cents
[−2.93, +.66] with HiFi-GAN and −1.68 cents [−4.43, +1.06] with Vocos.
Pooled F0 medians increase while the paired means decrease. Direction
agreement across 653 local word contrasts is 89.74% for the HiFi-GAN parent
and 88.51% / 88.82% for the combined reader. Under Vocos the corresponding
values are 89.28% and 88.97% / 88.97%.

The common word clock gives 24.07 ms median absolute word duration error.
Across 436 word boundaries, median absolute gap error is zero and P90 is
121 ms. Six predicted gaps exceed 35 ms where the reference gap is at most
35 ms. Three reference gaps over 100 ms are rendered at 35 ms or less. The
largest added gap is on `515-010`, which expands a 380 ms reference gap
to 1,463 ms. These alignment-based gaps describe the shared time controls.

### Comparison with the deployed reader

The combination with Vocos lowers mean passage mel error relative to the
deployed parent with HiFi-GAN by .286 dB [−.313, −.258] on Scarlet Letter
and .232 dB [−.250, −.212] on Secret Agent. Mean F0 error falls by 10.03
cents [−11.77, −8.14] and 4.85 cents [−8.10, −1.58] respectively. HNR
changes are −.192 dB [−.357, +.015] and −.395 dB [−.490, −.293]. Vocos
already improves the parent's acoustic measurements. The within-vocoder
comparisons above isolate the effects of the trained modules.

The combined Vocos reader meets the provisional median F0 and word duration
targets on this Scarlet Letter panel. Secret Agent F0 and both panels'
mel distance still exceed the respective targets. Keep both seeds as
listening candidates. The [streamed pause study](neural-streamed-pauses.md)
examines the large shared gap errors.

## Standalone playback

The modern three-paragraph passage rendered to 61.95 seconds with every
tested reader. The saved waveforms are mono PCM16 at 22.05 kHz. Under
both vocoders the longest 20 ms-window quiet run below −45 dBFS was
1.56 seconds. No waveform reached PCM clipping.

| Vocoder | First CPU PCM, s | CPU wall time for 61.95 s, s | CPU real-time factor | GPU wall time for 85.19 s, s |
| --- | ---: | ---: | ---: | ---: |
| HiFi-GAN | 5.62 | 86.72 | 1.40 | 13.91 |
| Vocos | 3.50 | 8.04 | .13 | 8.54 |

The CPU commands feed one complete sentence and wait for the first PCM
before closing stdin. Then they feed the rest of the passage. Both rows
use the combined checkpoint for seed 573. The CPU commands allow up to
four threads and run on the same host during other renders. The GPU
timings include model loading and WAV writing for all five modern cases.
Recomposing one checkpoint and replaying one held paragraph reproduced
the checkpoint, waveform, control and gain files byte for byte.

The five modern passages were also rendered in level-matched blind pairs.
The reference-first clips for `602-026` and `515-010` isolate a removed
long pause and an extended pause respectively. Direct audio input was
unavailable to the reviewer in this session. Keep the current default
reader while the listening comparison remains open.

## Reproduction

Use the checkpoints and assets from the [word pitch](neural-book-balance.md)
and [spectral targets](neural-spectral-targets.md) studies.

```bash
. local/env.sh
r=local/combined-readers
s=local/cori-speech/catalog-92/sources/secret-agent-v2
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-combined-readers.json
pitch="$s/word-balance/intervals/ordinary.pt"
mkdir -p "$r/models"
for seed in 573 574; do
    python -m experiments.neural.acoustic_boundaries compose \
        "local/inventory-bands/fit/upper/$seed/neural.pt" "$r/models/combined-$seed.pt" --pitch "$pitch"
done
for vocoder in hifi vocos; do
    models=(--model "$vocoder-parent" local/cori-speech/neural/neural.pt --model "$vocoder-pitch" "$pitch")
    for seed in 573 574; do
        models+=(--model "$vocoder-upper-$seed" "local/inventory-bands/fit/upper/$seed/neural.pt"
                 --model "$vocoder-combined-$seed" "$r/models/combined-$seed.pt")
    done
    python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-$vocoder" \
        --edition scarlet-letter --protocol "$p" --vocoder "$vocoder" "${models[@]}"
    python -m experiments.evaluation.willows_panel "$s/book.txt" "$r/secret-$vocoder" \
        --edition secret-agent --vocoder "$vocoder" "${models[@]}"
done
```

For each book, verify both manifests and the matching `text.json`, then
link the twelve reader folders under one frozen directory. Merge the
`models` and `files` maps into its `frozen.json` and verify it again with
`experiments.evaluation.willows_score.verified_render`. Retrieve Scarlet
Letter sections 2, 8 and 27 with `training.corpus.fetch_catalogue_book` after
freezing. Score with `experiments.evaluation.willows_score --accents --harmonics`
using the pinned Whisper setup from the [inventory scale study](neural-inventory-scale.md).
Reuse the existing Secret Agent `reference-bracketed` alignments with both
flags on the `score` function.
