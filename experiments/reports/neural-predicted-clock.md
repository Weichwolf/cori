# Learning pitch on the reader's own clock

Keep [Duet](neural-melody.md) selected. Training on predicted durations
improved the shape of individual vowels and the correlation between word
pitches. The broader pitch corrections compressed the voice. The most
conservative model, Detail, preserved the median pitch error across both
seeds but did not reliably improve it.

## Data and objectives

Take the same 21,723 inventory clauses as the [accent runs](neural-accents.md).
Join adjacent clauses within one clip only when both phone and frame indices
are contiguous. This gives 6,824 training passages and 215 validation passages
on tracks 5, 110, 211 and 326. These passages include 4,245,342 predicted
frames. Use words and punctuation to compute the pronunciation, timing,
pauses, voicing, energy and pitch with Duet. Cache these text predictions
before loading recorded pitch. For each word, map each predicted voiced
frame centre by fractional rank into the recorded voiced frames. Exclude
silence and words without voiced frames on either side. Different syllables
can occupy the same rank when stress or voicing differs. This proxy cannot
establish playback quality. Its scores are on a different clock from
the previous clause runs.

Train the following corrections for 1,500 updates with the prior Spread
loss and seeds 327 and 328. Hold Duet and the waveform decoder fixed.

- Base uses the 105,409 parameter accent network unchanged.
- Detail removes the voicing-weighted local mean of its correction during
  training and playback. The window spans 31 frames, about 360 ms.
- Split adds a learned phrase correction to Detail. It pools hidden states
  every eight frames, applies three dilated residual blocks, then interpolates
  to the original rate. Total parameters added are 184,257.

Repeat Base and Split with the Phrase loss. Smooth voiced pitch in 31-frame
windows at stride eight. Penalize the absolute error in mean absolute deviation
around the passage mean, weighted by voiced coverage. The multiplier is .55.
This addresses the reduced pitch range heard in initial renders. All ten fits
used the same held-set selection criterion as the prior accent runs. Each fit
took about 12–23 s on RTX 3060 after caching. Peak GPU allocation including
preparation was 1,685 MiB on the Detail 327 rebuild. Its selected weights
matched exactly after rebuilding from inventory data.

Duet gives 180.16 cents mean absolute error on the predicted voiced clock.
At steps 250, 750 and 1500, Base 327 gives 176.39, 176.41 and 172.27.
Split with Phrase loss gives 177.92, 175.70 and 173.54. Detail 327 reaches
177.15 at its selected step 1250. Validation also considers 1,502 potential
accents. The largest improvement on this clock did not survive playback.

## Text-only playback

Freeze the development readings before opening originals. Use two joint
alignments with Duet in each. All 859 words matched. Median word duration
error was 30 ms throughout. Pitch is the pooled median absolute error in
cents. Span is median per-passage P90 minus P10 in cents, 743 in the
originals. The change column averages the paired changes in median pitch
error across 32 passages. Negative values favor the candidate.

| Model | Step | Mel dB | Pitch | Span | Word correlation | Change | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Duet | | 5.44 | 101.87 | 604 | .728–.729 | | |
| Base 327 | 1000 | 5.44 | 113.56 | 494 | .741 | +10.40 | 10 |
| Detail 327 | 1250 | 5.43 | 101.87 | 589 | .739 | −0.18 | 19 |
| Split 327 | 1250 | 5.47 | 111.73 | 506 | .743 | +11.59 | 12 |
| Detail 328 | 1250 | 5.42 | 101.87 | 586 | .736 | +2.25 | 14 |
| Phrase Base 327 | 1250 | 5.47 | 107.56 | 565 | .747 | +5.90 | 15 |
| Phrase Base 328 | 1250 | 5.44 | 108.92 | 552 | .744 | +7.31 | 12 |
| Phrase Split 327 | 1500 | 5.46 | 106.57 | 564 | .746 | +2.64 | 16 |
| Phrase Split 328 | 500 | 5.46 | 107.56 | 556 | .736 | +5.10 | 11 |

Base and Split without Phrase loss were screened on playback only with
seed 327 because both lost substantial pitch range. The paired bootstrap
interval for Detail 327 is −2.33 to +2.14 cents. On 216 common stressed
vowels its peak error fell from 143.64 to 139.83 cents while release error
rose from 116.34 to 121.07. On 218 vowels Detail 328 repeated the pattern,
142.72 to 138.70 and 118.44 to 123.42.

## Listening

I listened to eight anonymous active-level matched pairs on new text.
I weakly preferred Phrase Split 327 on five, including the coffee exchange
and the moving dot. Duet sounded more animated on bicycle, library and
platform. Repeating those prompts with Detail 327 gave four weak preferences
for Detail, two for Duet and two ties. Familiarity and a single listener
limit these results. Both readers choose the present-tense vowel in “I read
the number twice. It was exactly the same.” The next experiment should test
context-sensitive pronunciation on fresh minimal pairs. CPU playback and
streaming of the coffee exchange were clear, without obvious clicks or loops.

Against the level-matched original, Detail 327 had its largest gain on
0059. The pause before “to state” sounded plausible but the first sentence
lacked the original's emphasis on “fate”. In its largest loss, 0020, the
voice rushed past “friend”. In 0053, the largest loss for Split 327, the
words around “circle” ran together and the pitch sounded flat.

## Rebuild

Use the [lab setup](../../docs/control-lab.md), the original Duet render directory
and fresh output folders. The two commands below reproduce the ten fits.

```bash
. local/env.sh
w=local/cori-speech
a=local/predicted
python -m experiments.neural.predicted_clock "$w" "$a" --losses spread
python -m experiments.neural.predicted_clock "$w" local/phrase-clock --losses phrase --architectures split base
for m in base327 detail327 split327 detail328 phrasebase327 phrasebase328 phrasesplit327 phrasesplit328; do
  root="$a"
  if [[ $m == phrase* ]]; then root=local/phrase-clock; fi
  python -m experiments.evaluation.reading_trials "$root/$m/attention.pt" "$w/test-$m"
done
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/clockfirst" "$models" "$w"/test-{duet,base327,detail327,split327}
python -m experiments.evaluation.reading_alignment "$w/clockphraseeval" "$models" "$w"/test-{duet,phrasesplit327,phrasebase327,detail328,phrasesplit328,phrasebase328}
for out in "$w"/{clockfirst,clockphraseeval}; do
  python -m experiments.evaluation.paired_readings "$out" test-duet
  python -m experiments.neural.accent_playback "$out"
done
for m in "$w/duet" "$a/detail327" local/phrase-clock/phrasesplit327; do
  python -m experiments.evaluation.modern_readings "$a/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-clock.json
done
python -m experiments.evaluation.listening_pairs "$a"/new/{duet,phrasesplit327}/attention "$a/slow" --seed 10899880262198670390
python -m experiments.evaluation.listening_pairs "$a"/new/{duet,detail327}/attention "$a/fast" --seed 4838342825250956577
```
