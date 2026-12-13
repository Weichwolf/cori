# Waveform periodicity during acoustic inventory expansion

The [larger inventory fit](neural-inventory-scale.md) improved word spectra
on two books and raised the error in strongly voiced harmonicity. The
[decoder periodicity study](neural-decoder-periodicity.md) recovered some of
that harmonicity using a one-sided loss through Vocos. Apply the same
waveform constraint to the broader inventory fit. Use a predicted clock for
the waveform term so it measures the deployed reader's behavior.

Train on the four original books and ten inventory chapters of The Secret
Agent. Keep the 2,400 updates, seeds 573 and 574, batch budget of 4,096 mel
frames, and AdamW learning rate of 0.00005. The added book supplies every
fourth acoustic batch. Fit the same 1,138,640 acoustic parameters for each
run. Use the earlier unregularized endpoints as matched controls.

On each fourth update, also render a complete inventory passage from
pre-frozen text controls. Use a separate sampler for these passages. Compare
the candidate waveform's autocorrelation at one local pitch period with
that of the frozen parent. Determine the period from the parent and mask to
speech with HNR above or equal to 10 dB and parent correlation above or equal
to .55. The floor allows a correlation decrease of .04. Compare weights 2
and 8 on the masked mean penalty. The two input layouts share the trainable
conditioning projection, acoustic blocks and mel head. The text layout
retains the inferred pitch accents. Gradients pass through frozen Vocos.

The 512 original fitting passages yielded 162,927 eligible frames. The 32
text-clock validation passages yielded 10,227 eligible frames. They are held
from the waveform loss and can occur in the aligned acoustic batches. Both
sets come from inventory chapters. The original acoustic split supplies a
separate 24-batch validation diagnostic. Evaluate the 2,400-update
endpoints on the held recordings.

Replaying the first and last controls in each of the three shards from the
current parent produced exactly the same tensors.

| Waveform weight | Aligned mel at 2,400 | Text penalty at 300 | At 1,200 | At 2,400 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | .65924 / .65993 | — | — | .04296 / .04492 | 54.38 / 55.63 | 1,941 |
| 2 | .66346 / .66115 | .00586 / .00588 | .00905 / .00952 | .00976 / .01263 | 70.39 / 67.80 | 2,382 |
| 8 | .66525 / .66499 | .00502 / .00625 | .00691 / .00854 | .01178 / .01352 | 68.09 / 66.10 | 2,382 |

Each pair lists seeds 573 and 574. The text penalty starts at zero for
the parent by construction. At 2,400 steps, weight 2 reduces the penalty
by 72–77% relative to the plain endpoints. The stronger weight gives a
larger aligned mel error and a higher endpoint penalty in both seeds.

## Held recordings

Use 16 [Scarlet Letter paragraphs](../protocols/scarlet-letter-inventory-periodicity.json)
from archive sections 17 and 19, pinned by text hash. Select eight paragraphs
of 35–120 words per section by sorting a SHA-256 hash of the section and
paragraph index. Check the resulting 1,106 words for twelve-word overlap
with the fitting transcripts. Freeze all seven candidate readers from text
with Vocos before retrieving the references. Also freeze the earlier [Secret Agent
panel](../protocols/secret-agent-development.json) for an in-domain check and
four [new contemporary prompts](../protocols/modern-inventory-periodicity.json)
for level-matched listening.

### Scarlet Letter results

Three paragraphs failed endpoint or anchor checks. The 13 scored passages
contain 874 words, 5,069 shared voiced points and 2,042 shared strongly
harmonic points. All seven readers have byte-identical text controls and
gain envelopes. Word duration error is 22.79 ms at the median and 84.30 ms
at P90. The other pooled medians are below, with seeds 573 and 574 in each
pair.

| Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | ---: | ---: | ---: |
| Parent | 6.150 | 220.454 | 3.920 |
| Plain | 6.063 / 6.066 | 206.961 / 206.961 | 6.023 / 5.916 |
| Weight 2 | 6.207 / 6.182 | 209.397 / 209.397 | 4.143 / 4.185 |
| Weight 8 | 6.252 / 6.218 | 206.617 / 206.617 | 4.155 / 3.970 |

Average the two seeds within each passage to compare arms. Weight 2 lowers
HNR error by 1.716 dB relative to plain [−1.883, −1.580]. Weight 8 lowers
it by 1.953 dB [−2.224, −1.724]. The corresponding mel errors rise by .139
dB [+.111, +.169] and .209 dB [+.180, +.240]. Plain improves mel error by
.143 dB [−.182, −.102] relative to the parent. Weight 2 has a mean
mel difference of −.004 dB [−.026, +.018] from the parent. These descriptive
95% intervals resample passages, treating passages within a chapter as
independent. Both weights improve HNR and raise word mel error on every
passage relative to plain.

HNR P90 falls from 14.19 / 14.16 dB with plain to 11.18 / 11.74 dB at
weight 2 and 11.50 / 11.14 dB at weight 8. The parent's HNR P90 is 11.69 dB.
The seven readers are still above the spectral and F0 development targets.

### Secret Agent results

Six passages cover 442 words, 2,439 shared voiced points and 900 shared
strongly harmonic points. Word duration error is 24.07 ms at the median.

| Reader | Word mel error, dB | F0 error, cents | HNR error, dB |
| --- | ---: | ---: | ---: |
| Parent | 5.669 | 113.193 | 3.533 |
| Plain | 5.558 / 5.574 | 103.698 / 104.955 | 4.973 / 4.850 |
| Weight 2 | 5.744 / 5.704 | 107.565 / 103.698 | 3.650 / 3.832 |
| Weight 8 | 5.848 / 5.829 | 104.955 / 104.955 | 3.779 / 3.798 |

Against plain, weight 2 lowers mean passage HNR error by 1.104 dB
[−1.428, −.801] and raises mel error by .117 dB [+.097, +.135]. Weight 8
lowers HNR error by 1.180 dB [−1.547, −.818] and raises mel error by .186 dB
[+.164, +.211]. The HNR gain and mel cost repeat across both books. The
waveform constraint restores much of the parent's harmonicity while giving
up the spectral advantage of the plain fit. The four checkpoints remain
comparison candidates. The [frequency-weighted target study](neural-spectral-targets.md)
tests preservation on different bands of the aligned mel targets.

### Natural variation

For context, measure harmonicity on the 118 human reading pairs from the
[sentence rhythm study](neural-rhythm.md). Align each word at five equally
spaced phase points. On 946 shared points where the first reading has HNR
of at least 10 dB, the median absolute difference is 3.32 dB and P90 is
9.78 dB. Requiring at least 10 dB in both readings leaves 848 points, with
a median of 3.00 dB and P90 of 8.51 dB. These inventory passages include
natural changes of delivery, context and recording conditions.

### Standalone playback

Both weight settings rendered a new sentence on CPU as 4.16 seconds of
22.05 kHz mono PCM. A CPU pipe to the weight-2 reader emitted its first
PCM after 3.41 seconds from process launch while stdin was still open.
That measurement includes model loading.

The four new prompts were rendered in blinded, level-matched pairs. Two
original-first comparisons isolate passage `619-024`, the largest HNR
recovery, and `619-032`, the largest spectral regression. The audio channel
did not deliver the comparisons to the reviewer for direct listening.

## Reproduction

Use the inventories and matched plain continuation from the [inventory scale
study](neural-inventory-scale.md). Rebuild the text controls with the
same parent as [the acoustic boundaries study](neural-acoustic-boundaries.md).

```bash
. local/env.sh
r=local/inventory-periodicity
s=local/cori-speech/catalog-92/sources/secret-agent-v2
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-inventory-periodicity.json
mkdir -p "$r/controls"
for i in 0 1 2; do python -m experiments.neural.retime_freeze "$r/controls/x$i.pt" "$i"; done
python -m experiments.neural.willows_trials "$r/fit" --steps 2400 --edition secret-agent \
    --inventory "$s/inventory" --periodicity-controls "$r/controls"
models=(--model parent local/cori-speech/neural/neural.pt)
for seed in 573 574; do
    models+=(--model "plain-$seed" "local/corpus-scale/ten/$seed/neural.pt")
    for weight in 2 8; do
        models+=(--model "weight-$weight-$seed" "$r/fit/periodicity-$weight/$seed/neural.pt")
    done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m experiments.evaluation.willows_panel "$s/book.txt" "$r/secret-frozen" \
    --edition secret-agent "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 17 19
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/scarlet-frozen" "$r/scarlet-scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
```

For the Secret Agent comparison, verify the manifest and score against
the `reference-bracketed` clips, ranges and grids from the inventory scale
study.
