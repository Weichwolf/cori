# Phonation and whispered dialogue

Keep the [paragraph reader](neural-paragraphs.md). Lowering periodicity
works acoustically, but the voice becomes grainy and the listening result
does not transfer reliably to longer prose. These probes remain outside
the default CLI. Only one validation passage had a matching explicit cue.

## Acoustic labels

Use the corrected four-book inventory. Skip all four held tracks before
reading waveforms for label extraction. At aligned vowel frames remove DC
from 40 ms at 16 kHz. Compute the FFT autocorrelation and divide each lag
by the geometric mean of its two overlapping energies. Keep the maximum
between 85 and 420 Hz. Use the same estimator at 22.05 kHz for synthesis.

The cache covers 21,545 intact training clauses and 4,344,753 frames. Of
21,122 clauses with at least 12 vowel frames, the 1st, 50th and 99th
percentiles of median periodicity were .810, .953 and .984. I listened
to the extremes. Many of the lowest values were brief ordinary exclamations
or sibilant words such as “yes” and “first”. Even the five-word minimum
returned ordinary speech, including “and as to being quick”. The explicitly
whispered “I am satisfied” still had .882 median periodicity. Treat these
measurements as continuous acoustic features.

## GPU screen

Freeze the selected acoustic model without half-word prominence offsets
on aligned training clocks. Check frame counts and mel targets against the
separate waveform cache. Keep clips whose SHA256 ID begins with a byte
below 35 for inner diagnostics (594,495 frames). The parent already trained
on this inventory. These diagnostics measure the new components on aligned
clocks. External validation uses text alone.

Use full clauses in length buckets with masked padding. Require a vowel and
parent voicing probability at least .7. Of 1,387,194 eligible frames including
the inner split, 17,393 have periodicity below .5. The first MLP takes 80
predicted log mel bands, pitch and voicing. Two SiLU layers predict a bias
and slope bounded to ±3 natural log units. Regress recorded log mel against
bias plus slope times (0.95 − periodicity)/0.6 clipped to [−.1, 1].
Minimize frame-centred L1 plus .35 absolute log level error and .003 mean
squared slope, with up to fourfold weight on weak frames. AdamW at .003,
gradient norm limit 1, BF16, 800 steps of about 16,384 frames. The following
errors measure spectral shape in dB on weak inner frames using the measured
control. This is an oracle diagnostic only. The unchanged parent scored 5.505.

| Model | Width | Bands | Seeds 483 / 484 at step 800 | Seeds 487 / 488 | Seconds per fit |
|---|---:|---:|---:|---:|---:|
| Smooth | 64 | 12 interpolated | 5.346 / 5.359 | 5.384 / 5.373 | 18.7–18.9 |
| Fine | 64 | 80 | 4.694 / 4.695 | 4.749 / 4.730 | 2.0–2.1 |
| Wide | 192 | 80 | 4.772 / 4.761 | 4.766 / 4.726 | 2.2–2.3 |

Fine seed 483 scored 4.903, 4.773 and 4.694 at 100, 300 and 800 steps.
Its bias alone scored 5.316. Across all eligible inner frames the full score
was 5.549 against 5.730 before correction. For text playback discard the
bias, average the two slopes and apply an explicit strength weighted by
predicted voicing and smoothed over five frames. Change only quoted speech
followed within four words by “whispered” or “whispering”. This heuristic
can miss earlier cues and mistake unrelated mentions for instructions.

The second approach learns an independent noise decoder with exponential
gains and a 1,024-sample transposed convolution at stride 256. Train through
the generated audio against seven-band smoothed recorded log mel with up
to two log units of bass attenuation. Optimize absolute frame error plus
half the mean profile error. AdamW cosine .004 to .0002, 1,000 updates at
about 2,048 frames. Score on 24 fixed inner batches. Width 64 scored .576
and .572 natural log frame error, width 192 scored .563 and .566 for seeds
485 and 486. Width 192 seed 485 went from 1.182 to .692 to .618 to .563
at steps 1, 100, 300 and 1,000. Fits took 4.3–5.0 seconds. All 16 fits
used the RTX 3060 with peak allocated tensors below 1.5 GiB during
training excluding cache building. Normalize the noise against local
seven-frame RMS and mix it into indicated voiced regions with a fixed
text-derived random seed.

## Text-only playback

On twelve new lines the mean vowel periodicity fell from .903 to .821 at
half Fine strength and .566 at full strength. Full Smooth gave .886, full
Wide .583. The noise decoder at .65 gave .682 for both seeds. Freeze all
outputs before comparing to the held book passage 211-0028. Cori's “Who's
there?” measured .793 across 44 vowel frames against .922 from text,
.805 with half Fine and .622 with full Fine. I heard the level-matched
original next to all three. Cori was airy and intimate. The nearest score
still sounded voiced and the stronger versions were rough. Standalone CPU
playback of both probes was intelligible. No loops or clicks stood out.

Anonymous active-level matched comparisons against the default, one
listener, 12 pairs per row. Repeated panels reuse the same text. “Short”
uses modern-phonation.json, “Extra” and “Prose” the respective suffixes.

| Panel | Model | Strength | Training seeds | Preferred | Shuffle seed |
|---|---|---:|---|---:|---:|
| Short | Fine | 1 | 483–484 | 2 | 11849919384626721178 |
| Short | Fine | .5 | 483–484 | 8 | 12150714554260560368 |
| Extra | Fine | .5 | 483–484 | 8 | 7206991097955497298 |
| Prose | Fine | .5 | 487–488 | 3 | 3367827798748569324 |
| Prose | Fine | .5 | 483–484 | 5 | 10006954046305960357 |
| Short | Fine | .5 | 487–488 | 6 | 10280031293743119359 |
| Short | Noise | .65 | 485 | 1 | 387895613985255954 |
| Extra | Noise | .3 | 486 | 4 | 8979566324309351854 |

The noise was particularly intrusive on “Can you hear me?”. At half Fine
strength I liked “Please be quiet” but heard a loss of clarity in longer
lines such as the one about the stairs on the repeat fit. The two seed
groups both lost on Prose. There is little justification for scaling the
same control. A better target should separate coherent voiced energy,
broadband aspiration and consonant noise over time.

## Reproduction

Use the [lab setup](../../docs/control-lab.md), paragraph checkpoint, corrected inventory
and [mel overlay](neural-transitions.md). Keep all generated data local.

```bash
w=local/cori-speech
python -m experiments.neural.phonation_data local/phonation.pt
python -m experiments.neural.phonation_cache local/phonation.pt local/phon-base.pt
python -m experiments.neural.phonation_trials local/phonation.pt local/phon-base.pt "$w/phonation"
python -m experiments.neural.phonation_trials local/phonation.pt local/phon-base.pt "$w/phonationB" --seeds 487 488
python -m experiments.neural.aspiration_trials local/phonation.pt local/phon-base.pt "$w/aspiration"
python -m experiments.neural.phonation_playback local/phon-modern "$w"/phonation/{smooth,fine,wide}.pt
python -m experiments.neural.phonation_playback local/phon-check "$w/phonation/fine.pt" --book
python -m experiments.neural.phonation_playback local/asp-modern "$w"/aspiration/air192_{485,486}.pt --amounts .65 1
python -m experiments.neural.phonation_playback local/asp-extra "$w"/{aspiration/air192_486,phonation/fine}.pt --amounts .3 .5 --prompts experiments/protocols/modern-phonation-extra.json
CUDA_VISIBLE_DEVICES='' python -m experiments.neural.phonation_playback local/asp-cpu "$w"/{aspiration/air192_486,phonation/fine}.pt --amounts .3 .5 --book
for group in phonation phonationB; do
  python -m experiments.neural.phonation_playback "local/$group-prose" "$w/$group/fine.pt" --amounts .5 --prompts experiments/protocols/modern-phonation-prose.json
done
python -m experiments.neural.phonation_playback local/phon-repeat "$w/phonationB/fine.pt" --amounts .5
python -m experiments.evaluation.listening_pairs local/phon-modern/{base,fine-0.5} local/phon-half --seed 12150714554260560368
```

Use the corresponding folders and seeds in the table for the other pairs.
