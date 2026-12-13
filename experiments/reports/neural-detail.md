# Temporal detail and localized vowel learning

The selected CLI adds a small context-dependent vowel correction to
[Context](neural-context.md) and restores four dictionary entries.
The wider spectral refiners remain experiments.

## Spectral refiners

Freeze Context. Predict a residual over 80 log mel bands with a 128-channel
projection, five gated convolutions at dilations 1, 2, 4, 2, 1 and a
zero-initialized output projection. The residual is bounded to ±1.5 and
fades out in silence. This adds 596,048 parameters. Train on Context
predictions at aligned phone durations for all 21,036 intact inventory
units, preserving the four validation tracks. Each batch targets 3,072
frames. Mask padding and quiet target frames below −4.5 peak log magnitude.

Plain optimizes L1 plus .25 times first-difference L1. Motion adds .65
times the per-band error of average absolute movement at lags 1, 4 and
12 frames. Critic adds a least-squares adversarial loss weighted .12.
Light reduces that weight to .02. A four-layer discriminator scores
local windows of the 80-band sequence during training only. Use BF16
convolutions, AdamW at .0006 with cosine decay to .00005, gradient
norm limit one and discriminator AdamW at .0002. Select by the
non-adversarial objective for each variant on 12 fixed batches at
steps 0, 50 and every 250. Full scores average each of the 687 validation
clauses equally. All scores below are in natural log units.

| Variant | Selected steps 345 / 346 | Full L1 | Full movement error | RTX 3060 seconds per fit |
|---|---|---|---|---:|
| Context | 0 | .7083 | .2211 | — |
| Plain | 1500 / 750 | .7007 / .7005 | .2460 / .2456 | 10.9–11.2 |
| Motion | 1500 / 1250 | .7182 / .7204 | .1400 / .1379 | 10.5–11.1 |
| Critic | 50 / 50 | .7262 / .7286 | .1522 / .1508 | 17.1–17.6 |
| Light | 1500 / 1250 | .7237 / .7259 | .1391 / .1372 | 16.8–18.8 |

Peak allocation was 1,409 MiB. For Critic 345 sampled L1 rose from .694
to .713 at 50 steps and .744 at 1500. Motion 345 reduced sampled movement
error from .210 to .146 and .133. Matching the amount of change does not
ensure the change happens at the right instant.

Freeze the development WAVs before opening reference audio. All 859
words matched. In the first joint alignment Context scored 5.44 dB and
101.87 cents. Plain 345 gave 5.57 and 104.96, Motion 345 gave 5.62 and
106.24, Critic 345 gave 5.50 and 103.70. In the second alignment Context
gave 5.43 and 101.87, Motion 346 gave 5.61 and 104.96 and Critic 346 gave
5.44 and 103.39. Critic improved mel distance on only 8 and 9 passages
out of 32. The largest improvement was on 0028 and the largest regression
on 0053 for both seeds. I still heard a rushed transition at “circle I”
and an overly long pause before “and decide”. Light did not improve both
aligned criteria and was screened out before free reading.

On the eight new modern-detail pairs I weakly preferred Plain 345 on
three, Motion 345 on five and Critic 345 on six. All shared a problem in
“the children rushed outside”. The word “children” lacked an audible R,
and “outside” sounded closer to “outsaid”. Investigating this led to the
more localized experiment below.

## Separating said from side

The alignment dictionary gives said the same /s aj d/ sequence as side.
The CLI already used /s ɛ d/ for said. Training still contained 622
instances of said, versus 96 of side. The aligned median vowel duration
was 80 ms for said and 190 ms for side. Keep aligned phone boundaries
and replace only the vowel symbol of said before expanding training
features. Compare to the old labels with identical seeds and step budgets.

Learn three 32-dimensional corrections to the acoustic embedding of /aj/
when surrounded by /s/ and /d/ in the same word. One vector per relative
position lets the adjacent phones anticipate or carry over the vowel.
All existing weights, including the pitch encoders, stay frozen. Train
on full units containing the triplet, 854 with the original labels and
237 with corrected labels. The corrected units no longer count said as
an example of this vowel. Minimize weighted mel L1 on the vowel and
adjacent phones, plus .25 times absolute log duration error of the vowel
and .02 times mean squared correction. Use 300 AdamW steps, 4,096-frame
batches, cosine decay from .045 to .002 and no checkpoint search.

| Labels | Seed | Validation mel L1 at 0 / 100 / 300 | Final log duration error |
|---|---:|---|---:|
| Original | 347 | .676 / .661 / .665 | .184 |
| Original | 348 | .676 / .667 / .664 | .188 |
| Corrected | 347 | .676 / .637 / .639 | .090 |
| Corrected | 348 | .676 / .644 / .646 | .098 |

The initial log duration error was .196. Only four held clauses contained
the corrected triplet. Results are exploratory. In anonymous active-level
matched pairs I preferred Clean 347 on 6/8 modern-side sentences, Clean
348 on 4/8 and Clean 347 on 5/8 additional modern-side-check sentences.
“Inside”, “seaside” and “bedside” sounded clearer. Differences on “sides”
and “sighed” were less convincing. These are one listener's comparisons.

Select Clean 347 and add the missing R in children, grandchildren and
stepchildren. Prefer the expanded second syllable in circle, as in eight
of nine inventory alignments. The dictionary changes were audited on
four additional pairs. All four preferred variants happened to play
first. In 0053 the expanded ending sounded clearer but the word still
ended 210 ms early. In 0028 the word “decide” improved from 7.05 to
4.96 dB and from 40 to 10 ms absolute duration error. The other 30 WAVs
matched Context within one PCM unit. Across 859 words Context and the
selection scored 5.44 and 5.43 dB, 101.87 and 101.57 cents, both 30 ms.
This is a local pronunciation improvement. The aggregate difference
cannot establish a general voice improvement.

CPU, GPU and streamed playback sounded clean on the samples checked.
Streaming eight modern-side texts took 4.60 seconds for 21.80 seconds
of audio with 2.90 seconds cold startup, 35.9 ms median warm first block
and 0.71 peak PCM unit difference between full and chunked decoding.

A clean repeat gave .63856 mel error and .08940 log duration error for
Clean 347. The largest change in an embedding coefficient was .0056.
The four fits took 6.9–7.3 seconds each on RTX 3060, excluding data
preparation. Peak allocation reached 3,001 MiB with both datasets resident.

## Rebuild

Use Bash and the [lab setup](../../docs/control-lab.md). Start with Context and
test-context. Keep all model and audio outputs in fresh local directories.

```bash
w=local/cori-speech
r="$w/acoustic-detail"
v="$w/side"
python -m experiments.neural.detail_trials "$r"
python -m experiments.neural.vowel_trials "$v"
for name in plain345 motion345 critic345 motion346 critic346; do
    python -m experiments.evaluation.reading_trials "$r/$name/attention.pt" "$w/test-$name"
done
python -m experiments.evaluation.reading_trials "$v/selected/attention.pt" "$w/test-diphthong"
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/refine-read" "$models" "$w"/test-{context,plain345,motion345,critic345}
python -m experiments.evaluation.reading_alignment "$w/refine-read2" "$models" "$w"/test-{context,motion346,critic346}
python -m experiments.evaluation.reading_alignment "$w/diphthong-read" "$models" "$w"/test-{context,diphthong}
python -m experiments.neural.colour_playback "$v/book" "$w"/test-{context,diphthong} --seed 15280024932500614144
python -m experiments.neural.colour_playback "$r/book" "$w"/test-{context,critic345,motion345,plain345} --seed 2568851770449292501
for model in "$w/context" "$v/clean347" "$v/clean348"; do
    python -m experiments.evaluation.modern_readings "$v/new-${model##*/}" attention --models "$model" --prompts experiments/protocols/modern-side.json
done
python -m experiments.evaluation.listening_pairs "$v"/new-{context,clean347}/attention "$v/check" --seed 2429107109022683944
python -m experiments.evaluation.listening_pairs "$v"/new-{context,clean348}/attention "$v/check2" --seed 9425466360460212747
cp "$v/selected/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials "$v/stream" --prompts experiments/protocols/modern-side.json
```

Repeat the modern comparison with modern-side-check and seed
16840836522764432466 for Clean 347. For modern-detail compare Context
first to Plain, Motion and Critic 345 with seeds 12432028576893457610,
12893533870872856873 and 7394781306607731418 respectively.
