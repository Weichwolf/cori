# Phrase context and pronunciation

The selected local CLI checkpoint adds 38 inventory-derived pronunciation
variants to [the comma model](neural-timing.md). Keep the larger acoustic
model for further experiments. Its pitch gains repeat across seeds, but
the pacing and listening results do not justify a switch yet.

## Predicting slower changes

After attention, pool non-padding frames in groups of eight (93 ms). Apply
three residual convolutions with dilations 1, 2 and 4, then project and
interpolate back to the frame clock before predicting pitch, voicing and
energy. Extend the last valid centre through padding. Zero projection weights
and bias preserve the previous voice at initialization. The added branch
increases the acoustic model from 2,298,644 to 3,001,940 parameters.

Train 2,400 steps from the same comma checkpoint on 21,036 intact clause
units per experiment. The paired runs share the seed, bucket sequence,
validation sample and budget. Additional dropout changes the GPU random
sequence, so individual training examples can differ. Select by weighted
validation cost. The sampled validation mel MAE is shown at steps 1, 1000
and 2400. Times exclude corpus loading. Other evaluation jobs overlapped.

| Model | Seed | Sampled mel MAE | Selected step | RTX 3060 seconds | Peak MiB |
|---|---:|---|---:|---:|---:|
| Base | 322 | .7064 / .6818 / .6795 | 2400 | 43.0 | 1575 |
| Phrase | 322 | .7029 / .6803 / .6777 | 2400 | 51.5 | 1588 |
| Base | 323 | .7154 / .6875 / .6795 | 2000 | 47.4 | 1575 |
| Phrase | 323 | .7336 / .6832 / .6871 | 1750 | 53.6 | 1588 |

Two distinct evaluations follow. The first two columns use all 687 validation
clauses (140,791 frames) with aligned durations and no teacher pitch. The
remaining columns use audio synthesized solely from the 32 chapter-six texts
and then aligned jointly with each seed's controls. All 859 words matched.
The original pitch span is 743 cents. Locked chapters remained sealed.

| Model | Aligned mel MAE | Aligned voiced pitch MAE cents | Median mel dB | Median pitch cents | Word ms median / p90 | Pitch span cents | Word pitch correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial, first alignment | .6801 | 157.67 | 5.61 | 109.96 | 30 / 90 | 572 | .716 |
| Base 322 | .6835 | 157.53 | 5.57 | 111.73 | 30 / 100 | 546 | .725 |
| Phrase 322 | .6798 | 153.10 | 5.46 | 104.96 | 30 / 100 | 582 | .732 |
| Base 323 | .6798 | 157.83 | 5.54 | 110.31 | 30 / 92 | 530 | .714 |
| Phrase 323 | .6808 | 152.29 | 5.49 | 106.57 | 30 / 100 | 605 | .728 |

The phrase model reduced voiced pitch error with aligned and predicted
durations. The generated median duration ratio fell from .985 to .958 and
.963. In 0080 the phrase model still skipped the breath after “eyes”. In
0102, its worst pitch case at 198.9 cents for seed 322, the higher opening
and the long break after “nurses” were attenuated. “Through” sounded like
“true” and Elizabeth lost the first syllable.

## Listening and pronunciation

For anonymous listening, match RMS on 20 ms windows within 30 dB of each
clip's strongest window, apply common peak scaling and separate the versions
by half a second. The randomized key stores checkpoint hashes and A/B order.
One assistant listening pass on the ten modern texts preferred the original
four times and Phrase 322 three times, with three ties. In sorted prompt
order the choices were tie, B, A, A, A, tie, B, B, B, tie (seed
10093478287029429367, original folder first). The phone question remained
flat. The small sample and single listener make this exploratory.

Count word pronunciations in retained training clauses only, skipping all
four validation tracks. Require six observations of a variant and at least
two thirds of aligned tokens. Restrict changes to restoring dental fricatives,
word-final /ŋ/, dropped stops near the end or initial schwa. Alignment
choices are imperfect proxies for articulation. For example, “three” had 78
/θ/ and 29 /t/ onsets. “Through” had 131 and 29. “Watching” ended in /ŋ/
25 times out of 26. Elizabeth retained its initial vowel 42 times out of 60.
Leave the alignment dictionary intact. Separately correct the dictionary's
/ɒ/ in reopen, reopened, reopening and reopens using the base pronunciation
of open and its inflections.

On the four affected contemporary prompts, “three per cent”, “asked”,
“watching” and “behind” all sounded clearer. All four happened to be B in
this randomized comparison (seed 4208394627414889788). Adding the weak
onset fixed “Elizabeth” in 0102. The separate reopen correction was checked
on new library prose. An initial “three” can still sound close to “free”.
There is faint pitched noise in some multi-sentence pauses.

| Same alignment after pronunciation changes | Median mel dB | Pitch cents | Word ms median / p90 | Gap MAE ms |
|---|---:|---:|---:|---:|
| Initial | 5.59 | 109.96 | 30 / 90 | 16.99 |
| Diction, selected | 5.57 | 109.15 | 30 / 90 | 16.96 |
| Phrase 322 with diction | 5.42 | 104.96 | 30 / 100 | 17.18 |

On four further new texts with both models using these variants, I preferred
Diction on the library, train and drone passages and Phrase on the missing
keys. Keep both for research. Next isolate duration prediction from the new
branch to preserve phrasing while improving pitch.

## Reproduction

Start with [the lab setup](../../docs/control-lab.md) and the comma checkpoint.
Use Bash and fresh output folders.

```bash
w=local/cori-speech
for seed in 322 323; do
    for kind in phrase base; do
        flags=()
        if [[ $kind == phrase ]]; then flags+=(--phrase); fi
        python -m training.fit.reading_net "$w" "$w/$kind$seed" --seed "$seed" \
            --steps 2400 --pitch-bins --arch attention --contour \
            --warm "$w/gap-comma/attention.pt" "${flags[@]}"
    done
done
python -m experiments.evaluation.reading_validation "$w" "$w"/{gap-comma,base322,phrase322,base323,phrase323}/attention.pt
python -m training.fit.reading_pronunciation "$w" "$w/phrase322/attention.pt" "$w/phrase-diction"
for name in gap-comma base322 phrase322 base323 phrase323 diction phrase-diction; do
    python -m experiments.evaluation.modern_readings "$w/new-$name" attention --models "$w/$name"
    python -m experiments.evaluation.reading_trials "$w/$name/attention.pt" "$w/test-$name"
done
for seed in 322 323; do
    python -m experiments.evaluation.reading_alignment "$w/words-$seed" "$MFA_ROOT_DIR/pretrained_models" \
        "$w/test-phrase$seed" "$w/test-base$seed" "$w/test-gap-comma"
done
python -m experiments.evaluation.reading_alignment "$w/words-diction" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{gap-comma,diction,phrase-diction}
python -m experiments.evaluation.listening_pairs "$w"/new-{gap-comma,phrase322}/attention "$w/pairs" --seed 10093478287029429367
```
