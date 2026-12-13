# Frequency-weighted targets for acoustic continuation

The [waveform periodicity study](neural-inventory-periodicity.md) recovered
harmonicity at the cost of the plain continuation's word-spectral benefit.
This study moves the preservation term into the aligned log-mel targets.
The fitted reader retains the same architecture and inference cost.

On that earlier Scarlet Letter panel, match whole-word phone sequences and
sample at 25%, 50% and 75% of each phone whose duration reaches 30 ms on
both clocks. Compare log mel over five bands with active RMS matched per
passage. The plain continuation increased mean vowel error in the lowest
twelve bins from 11.38 to 11.78 dB, averaging the two seeds. It also raised
consonant errors in all five bands. For bins 60–79, the consonant mean was
6.59 dB for the parent, 7.56 dB for plain, and 6.54 dB for the previous
weight-2 periodicity variant. That diagnostic covers 494 vowels and 771
consonants. It samples matched phone interiors and measures absolute band
error. The word metric below measures additional timing and pronunciation
effects across the full matched words.

## Fitting

Reuse the ten-chapter [Secret Agent inventory mix](neural-inventory-scale.md)
and the same frozen text models. Run 1,200 AdamW updates with seeds 573 and
574, batches of up to 4,096 mel frames and learning rate 0.00005. Optimize
the conditioning projection, five acoustic blocks and mel head. The added
book supplies every fourth batch. For each batch, the original reader on
the same aligned inputs supplies one end of the target. The recorded log
mel supplies the other. The reconstruction and adjacent-frame losses use
the interpolated targets. Compare all four arms on the same schedule.

| Arm | Recorded target fraction |
| --- | --- |
| Plain | 1.0 in all bands |
| Uniform | 0.5 in all bands |
| Upper | Rises from 0.1 to 0.9 across the middle mel bands |
| Lower | Falls from 0.9 to 0.1 across the same bands |

The upper and lower ramps are mirrors centered between bins 39 and 40,
at about 1.7 kHz. They reach the plateaus near 1.05 and 2.73 kHz. The mean
recorded fraction is .5 across the 80 bands in all preservation arms.
The comparison uses the same number of updates and trainable parameters.
The preservation arms also compute the frozen parent's mel output in every
fitting batch. Fitting uses only inventory chapters. The validation loss
uses the original recorded target and 24 fixed aligned batches from the
four-book development split.

| Arm | Validation log mel L1 at 1,200 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: |
| Plain | .66042 / .65757 | 26.80 / 25.49 | 1,941 |
| Uniform | .66262 / .66117 | 42.22 / 41.79 | 1,980 |
| Upper | .66760 / .66628 | 42.96 / 40.72 | 1,980 |
| Lower | .66336 / .66235 | 42.37 / 40.58 | 1,980 |

Pairs follow seed order 573 and 574. Each run starts at .67603. The two
plain results at step 1,200 reproduce the corresponding values in the
earlier 2,400-step train logs exactly. Time includes validation and excludes
dataset loading on the RTX 3060.

Across the 24 aligned batches, the mean absolute departure from the parent
in bins 0–23 is .198 for plain, .103 for uniform, .029 for upper and .170
for lower, averaged over the two seeds. In bins 52–79, the departures are
.103, .058, .083 and .023 respectively. The target profiles thus produce
different acoustic outputs even with the same mean recorded fraction.

## Evaluation

Select 16 [new Scarlet Letter paragraphs](../protocols/scarlet-letter-spectral-targets.json)
from archive sections 3 and 5 among texts of 35–120 words by sorting hashed
section and paragraph indices. Check for exact twelve-word runs in fitting
transcripts. The selected panel contains 1,379 words. Freeze the parent and
all eight acoustic continuation endpoints with Vocos before opening the
reference audio. Reuse the earlier [Secret
Agent panel](../protocols/secret-agent-development.json) for within-book
generalization and render four [new modern prompts](../protocols/modern-spectral-targets.json)
for listening.

### Scarlet Letter results

Five paragraphs failed endpoint or anchor checks. One had a mismatched
word tier. The remaining 10 passages contain 858 words, 5,075 shared
voiced points and 1,934 shared strongly harmonic points. The nine frozen
versions have identical timing controls and gain envelopes. Word duration
error is 24.49 ms at the median and 81.80 ms at P90. Each pair of pooled
medians lists seeds 573 and 574.

| Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | ---: | ---: | ---: |
| Parent | 5.701 | 125.204 | 3.826 |
| Plain | 5.567 / 5.562 | 135.473 / 133.238 | 5.241 / 5.208 |
| Uniform | 5.605 / 5.596 | 130.229 / 129.903 | 4.138 / 4.164 |
| Upper | 5.616 / 5.614 | 126.424 / 126.732 | 3.792 / 3.797 |
| Lower | 5.625 / 5.620 | 133.238 / 131.549 | 4.844 / 4.943 |

Average the two seeds per passage before pairing. Relative to the parent,
plain lowers word mel error by .132 dB [−.160, −.103] and raises HNR error
by 1.308 dB [+1.092, +1.537]. Upper retains .087 dB of the mel gain
[−.096, −.077] and its HNR difference is −.012 dB [−.041, +.017]. Relative
to uniform, upper lowers HNR error by .355 dB [−.423, −.295] with a mean
mel difference of +.006 dB [−.013, +.023]. Upper's median pitch error is
near the parent's and remains above the 100-cent development target. The
descriptive 95% intervals treat passages from a chapter as independent.

The phone-phase diagnostic covers 507 matched vowels and 758 matched
consonants. In the lowest twelve bins, mean absolute error on consonants
is 7.03 dB for the parent, 8.11 dB for plain and 7.12 dB for upper,
averaging the seeds. On vowels in bins 40–59, the corresponding values
are 6.47, 6.70 and 6.35 dB. The targeted fit preserves the low-band
consonant scores while improving this higher vowel band.

### Secret Agent results

Six passages contain 442 words, 2,406 shared voiced points and 908 shared
strongly harmonic points. Word duration error is 24.07 ms at the median.

| Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | ---: | ---: | ---: |
| Parent | 5.669 | 114.189 | 3.572 |
| Plain | 5.579 / 5.603 | 101.867 / 104.955 | 5.230 / 5.177 |
| Uniform | 5.609 / 5.609 | 111.731 / 113.193 | 3.892 / 3.966 |
| Upper | 5.595 / 5.577 | 113.193 / 113.193 | 3.610 / 3.585 |
| Lower | 5.638 / 5.672 | 104.955 / 107.565 | 4.736 / 4.920 |

Upper improves mean passage mel error by .092 dB [−.098, −.085]
relative to the parent. Its HNR error increases by .036 dB
[+.004, +.073]. Relative to plain it lowers mean passage HNR error by
1.345 dB [−1.605, −1.086] and mel error by .029 dB [−.059, −.001].
Its F0 remains close to the parent's on both books. Retain both upper
checkpoints for the next listening comparison. The default CLI continues
to select the existing reader.

### CPU playback

The uniform reader rendered 5.96 seconds of 22.05 kHz mono WAV on CPU.
The upper and lower readers produced their first raw PCM blocks at 3.41
and 3.37 seconds with stdin still open. Both timings include process startup
and model loading.

The four modern prompts were rendered in level-matched blind pairs. Two
reference-first comparisons isolate `603-031`, where upper recovers the
most HNR error relative to plain, and `605-021`, where upper gives up the
most word mel improvement relative to plain. The audio channel could not
deliver the pairs for direct listening in this session.

## Reproduction

Prepare the same [inventory and Vocos assets](neural-inventory-scale.md)
and run from the repository root.

```bash
. local/env.sh
r=local/inventory-bands
s=local/cori-speech/catalog-92/sources/secret-agent-v2
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-spectral-targets.json
mkdir -p "$r"
python -m experiments.neural.willows_trials "$r/fit" --steps 1200 --edition secret-agent \
    --inventory "$s/inventory" --spectral-targets
models=(--model parent local/cori-speech/neural/neural.pt)
for mode in plain uniform upper lower; do
    for seed in 573 574; do models+=(--model "$mode-$seed" "$r/fit/$mode/$seed/neural.pt"); done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/book.txt" "$r/secret-frozen" \
    --edition secret-agent "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 3 5
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/scarlet-frozen" "$r/scarlet-scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
```

For the Secret Agent comparison, verify the frozen manifest and reuse the
`reference-bracketed` clips, ranges and grids from the inventory study.
Use `matched_phones` and `mel_samples` from
`experiments.evaluation.vowel_envelope_score` for the band diagnostic.
