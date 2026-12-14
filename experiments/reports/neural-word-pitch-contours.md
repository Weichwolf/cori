# Predicting pitch movement within words

The acoustic decoder study preserved similar F0 errors across its arms.
The existing word-accent predictor supplies a constant shift to each
word. This experiment adds a separately learned rise or fall within
the word and tests the effect of adding Seacole to the fitting mix.
All models use the same reader, Vocos checkpoint, and phone durations.
[Acoustic context comparison](neural-acoustic-phone-context.md) · [Earlier word pitch labels](neural-word-labels.md)

## Data and matched fits

Freeze text-derived word features and base pitch of the anchored Vocos
reader before attaching training labels. Temporarily bypass its fitted
word-accent head when producing those features. Keep one of every three
sorted inventory clips from the four original books and add the audited
Secret Agent and Seacole inventory clips. Each unit ends at a sentence
boundary or the end of its contiguous sequence of punctuation-bounded
clauses. Use groups of 4–60 words. Keep the established four-book
development tracks separate. In the two added books, use whole inventory
tracks congruent to three modulo five for checkpoint selection.

The verified cache contains 7,890 unique text units and 129,629 words.
The fitting split has 6,696 units and 110,964 words, including 1,159 units
and 28,542 words from Seacole. The remaining 1,194 units and 18,665 words
supply the internal comparison. Each cached unit matches its word count
and an eligible inventory chapter.

Split both prediction and observed voicing into halves by rank within
each word. Supervise a half with at least two voiced frames in both
readings. Weight it between .5 and 1 by the fraction of frames that
pass the checked-vowel pitch test. This test requires a vowel interior
and two voicing estimates within 70 cents. The target is the ordinary
log-F0 mean over that half. Every eligible half keeps a nonzero weight.

Fit the same width-64, one-block attention network. The scalar control
uses a shared shift in both halves. The two contour arms add a second
output for opposite shifts in the two halves, limited to about 48 cents
per half. They require support in both predicted halves for that slope.
Every arm keeps the shared shift centred within a clause and uses smooth
L1 on the pitch of each half, with .20 times the half-to-half movement
error and .25 times the relative pitch error of nearby words. Match
the original five-book source mix between scalar and contour. Add the
sixth book only to the expanded contour arm.

Sample by the inverse square root of group count per book, then take
64 sentence groups per AdamW update at .00055. Run seeds 901 and 902 to
700 updates. Select among 100, 350 and 700 by unweighted half-pitch MAE
plus .25 times within-word movement MAE on the fixed inner data. Average
the two selected models when playing each variant. Interpolate the
predicted shift around the midpoint of each word's voiced frames and
smooth over five frames, keeping the mel decoder's time grid.

On 48 fitting clips per added book, selected by hash of clip ID, the
median of clip median F0 values is 202.5 Hz for Secret Agent and
202.2 Hz for Seacole. Median within-clip P90–P10 ranges are 592.4 and
599.8 cents respectively. These samples have similar baseline pitch
register and range.

## Natural variation in the waveform metric

For each word, split the normalized waveform analysis positions into
two halves. Keep words with at least two pitch measurements in each
half common to every reader. Compute the difference between the half
means in cents. The error measures the rise or fall relative to a
reference. The direction statistic uses reference changes of at least
50 cents in magnitude.

Run the same measure on the 118 repeated inventory clauses from the
rhythm study. The two human readings share 193 eligible words. Their
within-word movement differs by 70.91 cents at the median, 117.50 cents
on average and 277.10 cents at P90. Direction agrees for 118 of 142
reference changes of at least 50 cents. These comparisons include
changes of context, performance and recording conditions and give a
scale for the metric. [Repeated inventory speech](neural-rhythm.md#repeated-inventory-speech)

## Internal results

The fitting pool supplies 209,394 eligible halves and 101,752 words
with support in both halves. The inner comparison retains 35,121 halves
and 17,024 words with both halves. These measures use aligned
recorded targets and predicted acoustic controls. Each row reports
the ensemble mean absolute errors in cents.

| Variant | Selected updates 901 / 902 | Half-pitch MAE | Within-word movement MAE |
| --- | ---: | ---: | ---: |
| Reader before the word head | — | 165.14 | 120.75 |
| Existing word head | — | 160.26 | 120.75 |
| Scalar, five books | 700 / 700 | 160.32 | 120.75 |
| Contour, five books | 350 / 700 | 158.52 | 109.21 |
| Contour, six books | 350 / 700 | 157.92 | 108.65 |

The five-book contour reduces inner movement error by 11.54 cents
relative to the split-matched scalar. The six-book contour reduces it
by a further .56 cents on the same inner comparison. Each GPU fit
takes 4.2–4.4 s on the RTX 3060, up to 820 MiB allocated, excluding
text feature and label preparation. The shared shift in a scalar head
cancels when calculating within-word movement.

## Reserved readings

Use eight newly chosen paragraphs from sections 7 and 23 of The Scarlet
Letter. Exclude the previous paragraph selections. Among paragraphs of
42–140 words, choose the first four hashes per section using
`word-pitch-contour-v1:{section}:{index}`. Use the same ten reserved
Seacole passages from the earlier voiced-narration experiment to test
the expanded model on unseen chapters of the added book. Freeze all
four variants from text and check the manifest before scoring each
reference. [Scarlet Letter protocol](../protocols/scarlet-letter-word-pitch-contours.json) · [Seacole protocol](../protocols/seacole-inverted-mel.json)

Seven Scarlet Letter passages and all ten Seacole passages align for
scoring. The locator missed an endpoint for `607-030`, which remains in
the frozen text panel. The scored panels cover 608 and 1,356 words.
All acoustic controls outside the pitch correction and every saved
gain envelope match byte for byte across the four readers.

| Panel and decoded metric | Parent | Scalar | Contour, five books | Contour, six books |
| --- | ---: | ---: | ---: | ---: |
| Scarlet Letter F0 median error, cents | 106.57 | 106.57 | 106.24 | 104.96 |
| Scarlet Letter within-word movement MAE, cents | 104.18 | 104.49 | 90.54 | 91.03 |
| Scarlet Letter word Mel median error, dB | 5.383 | 5.383 | 5.400 | 5.375 |
| Scarlet Letter strongly voiced HNR median error, dB | 3.640 | 3.709 | 3.624 | 3.549 |
| Seacole F0 median error, cents | 96.20 | 96.74 | 93.60 | 91.14 |
| Seacole within-word movement MAE, cents | 98.87 | 97.75 | 83.01 | 81.50 |
| Seacole word Mel median error, dB | 5.337 | 5.352 | 5.350 | 5.323 |
| Seacole strongly voiced HNR median error, dB | 3.774 | 3.752 | 3.742 | 3.778 |

The movement metric retains 314 words on Scarlet Letter and 714 on
Seacole. The median absolute movement of the six-book fit is 141.41 and
114.18 cents. The original reader produces 161.44 and 138.14 cents, and
the recordings measure 134.39 and 97.14 cents respectively. Direction
agrees on 222/238 and 468/506 of the strong changes for the six-book fit,
compared with 221/238 and 463/506 for the parent.

Mean passage movement error falls on all 17 passages for the six-book
contour against the parent. The means change by −14.22 cents [−17.31,
−10.62] on Scarlet Letter and −16.59 cents [−19.61, −13.24] on Seacole.
Mean passage F0 error across all shared pitch points changes by −3.78
cents [−6.42, −1.38] and −3.47 cents [−4.48, −2.45]. These descriptive
intervals use 10,000 paired passage draws with seed 901902. The pattern
replicates the movement gain of the five-book contour. Extra Seacole
training improves the Seacole scores and gives little additional
movement gain on Scarlet Letter.

Word duration medians stay at 22.88 and 20.84 ms. The parent and
six-book contour remain below the PCM limiter on every frozen clip.
The six-book contour is a listening candidate. Scarlet Letter remains
above the 100-cent median F0 target, and both books remain above the
5 dB Mel target.

## Playback and listening

The fresh contrastive-stress prompt produces 5.805 s of CPU audio with
the six-book contour. First PCM arrives after 3.703 s while stdin is
still open. The fragmented stream matches a single-write WAV byte for
byte. A separate check on the existing scalar checkpoint produces
194,560 identical PCM bytes before and after the code change.

Keep level-matched original and synthetic comparisons for
`623-024` and `717-003`, the largest passage gains in each book, and
`607-004` and `716-015`, the smallest. The audio interface omitted
the candidate sample offered for direct listening. The two new
contrastive-stress and dialogue prompts are in the blind listening
queue with both readers on identical duration controls.

## Reproduction

```bash
. local/env.sh
r=local/word-pitch-contours
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.word_pitch_contours freeze "$parent" "$r/controls.pt" \
    --secret "$s/secret-agent-v2/inventory" --seacole "$s/seacole/inventory"
python -m experiments.neural.word_pitch_contours labels "$r/controls.pt" "$r/labels.pt"
python -m experiments.neural.word_pitch_contours fit "$parent" "$r/labels.pt" "$r/fit"

models=(--model parent "$parent")
for name in scalar contour contour-expanded; do
    models+=(--model "$name" "$r/fit/$name.pt")
done
b="$s/scarlet-letter-v2"
p=experiments/protocols/scarlet-letter-word-pitch-contours.json
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" "${models[@]}"

asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/scarlet-frozen" "$r/scarlet-scored" \
    --edition scarlet-letter --protocol "$p" --accents --movement --harmonics \
    --whisper-model "$asr/small-en"
```

For Seacole, use edition `seacole` and
`experiments/protocols/seacole-inverted-mel.json` for both commands.
Supply `--aligned-reference local/vocos-inverted-mel/seacole-scored`
when scoring. For the repeated inventory comparison, apply
`willows_score.pitch_movement` to both recorded pitch arrays from
`rhythm_variation.pairs` and `rhythm_metrics.measure`, masking phases
without finite pitch in either recording.
