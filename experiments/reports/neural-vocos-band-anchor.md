# Broad spectral anchoring for Vocos magnitude adaptation

The [separate Vocos fits](neural-vocos-projection-parts.md) associated
most of the earlier harmonicity improvement and spectral regression
with magnitude adaptation. This study adds a penalty on changes to
the broad spectral envelope of the pinned decoder's waveform.

## Fit

Use the same 191 fitting passages and 52 inner passages, the same
combined reader, and the same 1,200 updates at seeds 853 and 854.
Train only the 263,169 magnitude coefficients and keep the phase
rows and Vocos backbone frozen. The unregularized magnitude fits
from the prior study provide the matched comparison.

On every update with acoustic predictions as input, decode with
both heads and reanalyze both waveforms with the same Hann STFT and
80-band mel matrix. Sum adjacent groups of ten mel amplitudes and
take logs. Subtract the mean across the resulting eight bands in
each frame to remove overall gain. Penalize the mean absolute
difference between these level-adjusted spectra during active
frames. The original harmonic loss still observes how power is
distributed around the measured fundamental and its multiples.

Compare weights .35 and 1.0 for the spectral anchor. Keep all
earlier losses and the recorded-mel update once every three steps.
Select on the same common inner criterion used in the earlier
experiment. Both seeds in both arms select step 1,200. The RTX 3060
takes 9.03–9.20 seconds per fit after feature extraction and peaks
at 1,067 MiB allocated.

## Inner reconstruction

The table uses acoustic predictions with aligned timing and measured
prosody. Each pair lists seeds 853 and 854. Values are in natural-log
units.

| Magnitude fit | Log mel MAE | Harmonic balance MAE | Drift from parent broad envelope |
| --- | ---: | ---: | ---: |
| Anchor .35 | .49797 / .49813 | .32229 / .32284 | .01320 / .01298 |
| Anchor 1.0 | .49943 / .49952 | .32774 / .32831 | .00694 / .00680 |

## Text-only evaluation

Freeze eight [previously unscored Secret Agent paragraphs](../protocols/secret-agent-vocos-band-anchor.json)
from chapter XIII. The selection has 673 words and no twelve-word
sequence from fitting transcripts. Six paragraphs and 524 words
pass reference anchoring and alignment. One endpoint and one word-tier
match fail. Reuse the earlier Seacole chapter XIX and Scarlet Letter
references. Verify the frozen manifests and compare byte-identical
phone controls, gain envelopes and phase projection rows across readers.

Measure broad spectral drift against the parent on the generated WAVs
over all non-silence frames. The unanchored magnitude fits drift by
.040–.043 natural-log units across panels. The .35 anchor reduces
drift to .012–.013 and the 1.0 anchor to .0066–.0069.

The following values are paired mean passage error changes against
the parent, in dB. Average the two seeds within each passage.

| Panel | Metric | Unanchored magnitude | Anchor .35 | Anchor 1.0 |
| --- | --- | ---: | ---: | ---: |
| Secret Agent, new paragraphs | Word mel distance | +.035 | +.006 | +.003 |
| | Strongly voiced HNR error | −.087 | −.088 | −.059 |
| Seacole, chapter XIX | Word mel distance | +.017 | −.005 | −.006 |
| | Strongly voiced HNR error | −.144 | −.145 | −.106 |
| Scarlet Letter | Word mel distance | +.052 | +.011 | +.007 |
| | Strongly voiced HNR error | −.156 | −.134 | −.096 |

Compared with the unanchored magnitude fit, the .35 anchor lowers
mean passage mel error by .029 dB [.019, .036] on the new Secret Agent
paragraphs, .022 dB [.016, .028] on Seacole and .041 dB [.035, .046] on
Scarlet Letter. Brackets give descriptive 95% passage bootstrap
intervals for the reductions. Its change in HNR error relative to
that fit is −.001 dB [−.009, +.008], −.001 dB [−.016, +.014] and
+.021 dB [+.014, +.029], respectively. The stronger anchor further
limits spectral drift and gives up more of the harmonicity gain.

The .35 fit's pooled median word mel distances at seeds 853 and 854
are 5.549 and 5.547 dB on Secret Agent, 5.302 and 5.302 dB on Seacole,
and 5.430 and 5.425 dB on Scarlet Letter. The Secret Agent word and
F0 medians remain above the development targets for spectral and
pitch error.

The level-matched example `515-044` contains both the largest HNR
improvement and the largest residual spectral error increase for
the .35 fit on the new panel. Two newly written prompts have blinded
comparisons. Direct listening audio was unavailable to the reviewer.

The seed 853 .35 fit produced a 3.82-second standalone 22.05 kHz mono
WAV on four CPU threads. It began emitting PCM in 3.49 seconds with
stdin open and the second sentence still pending. Delayed and
immediate input yielded the same 345,600 PCM bytes.

## Reproduction

Use the pinned assets and original training split from the
[projection study](neural-vocos-projection-parts.md).

```bash
. local/env.sh
r=local/vocos-band-anchor
prior=local/vocos-projection-parts
b=local/cori-speech/catalog-92/sources/secret-agent-v2
p=experiments/protocols/secret-agent-vocos-band-anchor.json
parent=local/combined-readers/models/combined-573.pt
mkdir -p "$r"
python -m experiments.neural.vocos_harmonics "$r/fit" --parent "$parent" \
    --reader-inputs --anchor-spectrum .35 1.0 --steps 1200 --seeds 853 854
models=(--model parent "$parent")
for seed in 853 854; do
    models+=(--model "magnitude-$seed" "$prior/fit/magnitude-$seed/attention.pt")
done
for seed in 853 854; do
    models+=(--model "weak-$seed" "$r/fit/anchor-0.35-$seed/attention.pt")
done
for seed in 853 854; do
    models+=(--model "strong-$seed" "$r/fit/anchor-1-$seed/attention.pt")
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/secret-frozen" \
    --edition secret-agent --protocol "$p" "${models[@]}"
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/secret-frozen" "$r/secret-scored" --edition secret-agent --protocol "$p" \
    --accents --harmonics --gaps --whisper-model "$asr/small-en"
```

The evaluation reused the existing section 15 word timestamps
after freezing the new renders. The new reference clips and grids
were cut and aligned for these paragraphs. For Seacole and Scarlet
Letter, score against the earlier aligned-reference folders.
