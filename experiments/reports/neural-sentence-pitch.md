# Pitch movement across sentences

Start with the [masked reader](neural-contrast.md) and keep its phone timing,
pitch encoders, breath layer and vocoder frozen. The goal is to recover
sentence emphasis without the flattened delivery of the previous
[word-level corrections](neural-prominence.md).

## Method

Freeze predictions from text on 6,824 inventory passages and 215 held
passages, 4,258,063 generated frames in total. Read targets only after
prediction. Summarize both the prediction and the recording by splitting
each word's voiced frames into two consecutive halves. Compare mean log
frequency only when both halves being compared have at least two frames.
A half may represent a different phonetic event on each side. This
measurement differs from the voiced frame errors after rendering.

Join adjacent punctuation-bounded clauses until a sentence ends or the
passage is exhausted. Keep the original book exclusions and validation
tracks 5, 110, 211 and 326. Train on 9,559 sequences containing 146,703
words. Evaluate 311 sequences containing 5,032 words. The longest has
66 words. The network sees clause punctuation, lexical neighbors, clause
position, predicted word duration and frozen BERT layer eight features.
The BERT context ends at each clause. A width-three convolution joins
neighbors and optional four-head Transformer blocks attend across clauses
within a sentence. Each block uses pre-normalization, GELU and a feedforward
width twice the hidden size. Project to two bounded log-frequency offsets
per word, initially zero. Preserve duration. At playback use the average
over seeds, interpolate at the quarter and three-quarter word positions
and smooth over five frames. Each offset is limited to about 173 cents.

Train with AdamW at .0008, gradient norm limit one, projection dropout
.25 and Transformer dropout .15. Shuffle length buckets of eight words
in batches of up to 192. Minimize smooth L1 on pitch in units of five
times natural log frequency with beta .25. Add a weighted absolute
difference between predicted and recorded standard deviations for each
sentence with at least six comparable halves. Mask padding and unvoiced
targets. Select the epoch by mean validation pitch MAE plus .6 times
mean spread error over seeds, including the unchanged reader at epoch
zero. Check epochs 0, 1, 2, 4, 8 and 12.

## Inventory validation

The unchanged reader has 165.10 cents MAE, 66.30 cents spread error
and 207.52 cents mean within-sentence spread. The recordings average
251.22 cents. Pitch columns below are cents averaged over individual
seeds before combining the networks. Epoch zero means the unchanged
model won. The table includes the last epoch for both rejected controls.

| Variant | Width / depth | Spread weight | Selected epoch | MAE at 4 / 12 | Selected MAE | Spread error | Spread |
|---|---|---:|---:|---|---:|---:|---:|
| Local | 64 / 0 | 0 | 0 | 160.19 / 159.48 | 165.10 | 66.30 | 207.52 |
| Sentence | 128 / 2 | 0 | 0 | 161.49 / 163.48 | 165.10 | 66.30 | 207.52 |
| Range | 128 / 2 | .6 | 1 | 161.48 / 163.35 | 161.38 | 69.65 | 199.91 |
| Compact | 64 / 0 | .6 | 12 | 160.28 / 160.55 | 160.55 | 65.33 | 206.23 |
| Large | 256 / 3 | .6 | 2 | 161.82 / 162.82 | 161.54 | 67.99 | 202.26 |
| Small | 64 / 0 | 1.6 | 8 | 163.27 / 162.73 | 162.33 | 63.65 | 209.89 |
| Expressive | 128 / 2 | 1.6 | 4 | 164.48 / 165.73 | 164.48 | 63.31 | 212.13 |

Seeds 413 and 414 for the first five, 413 through 416 for the last
two. At epoch 12 the two weight-zero controls compressed spread to
178 and 177 cents respectively. For Expressive the four individual
spreads at epoch four ranged from 201 to 218. Increasing network size
alone did not justify a long run.

| Parameters per seed | RTX 3060 seconds per 12 epochs | Peak allocated MiB |
|---:|---:|---:|
| 66,626 | 1.95–2.44 | 909 |
| 422,786 | 4.29–4.50 | 1,002 |
| 1,995,266 | 14.71–15.69 | 1,264 |

Times exclude prediction and feature preparation. Large overlapped
other work. The predictor runs on CPU at playback after BERT extraction.
Normalize the current GPU device name before looking up frozen BERT
weights. Previously the segment and pitch models alternated between
cuda and cuda:0, evicting the same weights. After the fix a repeat of
the 12 Compact prompts took 6.85 seconds including startup and produced
byte-identical WAVs and report.

## Free readings

Compare Compact, the lowest validation MAE among selected models,
and Expressive, the lowest spread error. On randomized level-matched
pairs from modern-sentence I preferred Compact on 2/12 and Expressive
on 8/12 (seeds 12297773463332987480 and 2892496336530016644).
On modern-sentence-check I preferred Expressive on 6/10 more pairs
(seed 1305756378060256955). I liked the stress on the last train
and the question about the ferry. The shifts are subtle. The pause
after the battery dies still feels long. The word three in the shopping
list still sounds like free. One listener on development stimuli cannot
establish a reliable preference. Verified CPU output and streamed two
sentences through Expressive without an audible click or repeat.

Render all 32 chapter-six texts for each candidate before comparison.
Median pitch span (P90 minus P10) was 640 cents for Masked, 642 for
Compact and 644 for Expressive against 743 for Cori. Mean absolute
span error per passage fell from 108 to 101 and 99 cents respectively.
In original-first triples (seed 5045840755083856878) I preferred
Expressive on 0046, the largest span improvement, and Masked on 0006,
the largest regression. Both versions rush the list of names in 0046.
Cori separates the names with short breaks and gives Beaufort a fuller
final syllable in 0006. Both models sound thinner than the recording.

Joint alignment matched 859 words in each arm. Word duration errors
were 20 ms median and 80 ms at P90 throughout.

| Reader | Median / P90 mel dB | Median pitch error cents | Word pitch correlation | Voiced coverage | Gap MAE ms |
|---|---|---:|---:|---:|---:|
| Masked | 5.20 / 7.49 | 94.89 | .7583 | .8845 | 15.26 |
| Compact | 5.19 / 7.49 | 100.39 | .7722 | .8907 | 15.25 |
| Expressive | 5.20 / 7.50 | 97.56 | .7654 | .8894 | 15.31 |

For Expressive, mel improved on 17/32 passages and pitch error on 12/32.
Paired mean changes in passage medians were −.017 dB with bootstrap
interval [−.058, +.031] and −.048 cents [−3.129, +2.879]. Neither shows
a reliable overall gain. The alignment flagged five extra gaps over
35 ms versus four with Masked. The additional flag before “and” in
“light and airy” was 40 ms and I heard continuous speech. The larger
shared gaps before “both” in 0037 and “do” in 0064 sounded like breaths.

I also compared 0004 (largest mel regression), 0094 and 0029 (pitch
extremes). I weakly preferred Expressive in all three. Both voices
rush through “lectures upon natural philosophy” where Cori takes a
breath. Provisionally select Expressive on the strength of the fresh
text comparisons and the modest improvement in pitch movement.
The five original-first comparisons were deliberately selected extremes.
Retain Masked for comparison. Emphasis and the placement of breaths
remain conspicuous differences. Independent test chapters remain sealed.

Streaming 16 sentences generated 47.94 seconds of audio. Cold start to
first output was 4.27 seconds. Warm median first block latency was
76.84 ms with real-time factor .075. Peak block difference from full
decoding was 4.38 PCM units or less. CPU CLI output matched the explicit
candidate file byte for byte on the parcel prompt.

## Reproduce

Start with the Masked checkpoint from the [lab](../../docs/control-lab.md). The
two commands below regenerate the same frozen inventory predictions.
The original runs shared a temporary copy of the word summaries.

```bash
w=local/cori-speech
python -m training.fit.sentence_pitch "$w/arcs" --modes local sentence range compact large
python -m training.fit.sentence_pitch "$w/arcs2" --modes small expressive --seeds 413 414 415 416
for n in contrast/masked arcs/compact arcs2/expressive; do
  python -m experiments.evaluation.modern_readings local/arc-new/${n##*/} attention --models "$w/$n" \
    --prompts experiments/protocols/modern-sentence.json
done
for n in arcs/compact arcs2/expressive; do
  python -m experiments.evaluation.reading_trials "$w/$n/attention.pt" "$w/test-arc${n##*/}"
done
python -m experiments.evaluation.listening_pairs local/arc-new/{masked,expressive}/attention \
  local/prom-blind-arcexpressive --seed 2892496336530016644
python -m experiments.evaluation.reading_alignment "$w/arc-read" "$MFA_ROOT_DIR/pretrained_models" \
  "$w"/test-{masked,arccompact,arcexpressive}
python -m experiments.evaluation.paired_readings "$w/arc-read" test-masked
python -m experiments.neural.colour_playback local/arc-book "$w"/test-{masked,arcexpressive} \
  --seed 5045840755083856878
cp "$w/arcs2/expressive/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/arc-latency --prompts experiments/protocols/modern-sentence.json
```
