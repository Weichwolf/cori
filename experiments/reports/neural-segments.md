# Contextual phone timing

The selected CLI checkpoint adds four timing networks to [Joint 8](neural-semantics.md)
and updates three dictionary entries. The earlier [word timing](neural-prominence.md)
model improved word durations but often sounded rushed. Predicting individual
phone changes lets the reader vary the vowel and consonant lengths independently.

## Setup

Keep the [BERT files](neural-semantics.md#local-setup) and UK dictionary.
Install the local stress file once for training and playback. Only use the
primary vowel index when the syllable count agrees and the stress assignment
is unambiguous. The pronunciations remain British.

```bash
w=local/cori-speech
python -m pip download --no-deps cmudict==1.1.3 -d local/pip
unzip -p local/pip/cmudict-1.1.3-py3-none-any.whl cmudict/data/cmudict.dict > "$w/hard20/stress.dict"
```

## Data and training

First run the frozen reader on 7,039 text-only inventory passages assembled
from complete clauses. Then load aligned targets. The 21,036 training units
contain 146,703 words and 493,848 generated speech phones. Supervise 447,761
phone durations where all symbols of that word agree with the alignment and
the phone has positive length. Supervise total word length even when the
phones differ. Exclude silence from both losses. Training primary vowels
averaged 109.23 ms versus 107.59 predicted. Other vowels in words with
known stress averaged 65.67 ms versus 67.39 predicted.

Each phone sees five phone symbols and word starts, lexical and punctuation
features and the original predicted log duration. Stress adds 12 position
and stress cues. Context also projects the first BERT piece of the word
to 32 channels. Use two residual convolutions at dilations one and two,
dropout .15, and a zero-initialized linear output. Clamp predicted log
duration changes to ±.5. Optimize smooth L1 on phone lengths with beta
1.5 frames plus .35 times smooth L1 on word totals with beta 3 frames.
Use AdamW, gradient norm limit one, cosine decay from .001 to .0001 and
up to 256 complete clauses per batch. Mask padding and clamp durations
before taking logs, including when inference groups short and long clauses.

Select each seed by phone MAE plus .35 times word MAE at epochs 0, 1, 2,
4, 8, 12, 16, 24 and the last epoch, where applicable. Average corrections
before rounding to 2–30 frames. Keep the original silence durations. The
validation set on tracks 5, 110, 211 and 326 contains 687 clauses, 5,032
words and 15,492 scored phones. Errors below are ensemble means in ms.
Times cover training and validation on the RTX 3060, excluding input preparation.

| Model | Parameters per seed | Selected epochs | Seconds per seed | Phone MAE | Word MAE |
|---|---:|---|---:|---:|---:|
| Joint 8 | — | — | — | 18.13 | 41.44 |
| Plain 64 | 42,993 | 16, 16 | 5.83–5.86 | 16.91 | 37.38 |
| Stress 64 | 43,761 | 12, 16 | 5.85–5.87 | 16.80 | 36.91 |
| Context 64 | 70,417 | 16, 12 | 6.35–6.72 | 16.12 | 33.85 |
| Wide 128 | 181,137 | 16, 12 | 6.90–6.97 | 15.83 | 33.49 |
| Long 128 | 181,137 | 40, 40, 24, 16 | 17.13–25.89 | 15.35 | 32.70 |

The first four runs used seeds 362 and 363. With Wide 362, phone MAE fell
from 18.13 to 16.55 at epoch four and 15.95 at 16. Run the same architecture
for 40 epochs with seeds 364–367. This changes both budget and ensemble size.
Peak allocated CUDA memory during fitting was 1,191 MiB or less. Long reduced
MAE on 1,098 primary nuclei from 23.01 to 16.97 ms, on 1,463 other vowels in
words with known stress from 16.95 to 14.03 ms, and on 9,257 consonants from
16.41 to 14.61 ms. Predicted speech time was 1.006 times recorded speech time.

## Free playback

Render the 32 chapter-six scripts independently of the recordings, then
align each comparison together. All readers matched 859 words. This is
repeated development testing. The independent chapters remain sealed.

| Model | Median mel dB | Median pitch cents | Word median / mean / P90 ms |
|---|---:|---:|---|
| Joint 8 | 5.31 | 96.20 | 30 / 39.15 / 90 |
| Previous word timing | 5.29 | 93.60 | 20 / 33.32 / 80 |
| Stress | 5.24 | 95.67 | 20 / 34.37 / 90 |
| Context | 5.29 | 94.89 | 20 / 32.67 / 80 |
| Wide | 5.23 | 94.89 | 20 / 32.19 / 80 |
| Long | 5.20 | 95.32 | 20 / 31.82 / 80 |

I compared matched-level pairs with concealed order. On twelve new prompts,
I preferred Wide in seven and Long in six. On a further twelve I preferred
Long in seven. It gave a clearer separation in “took my hand” and “the first
lesson was free”. Some weak syllables still run together. The train question
has little rise. This small single-listener comparison gives weak evidence
of preference. The consistent held duration improvements and spectral gain
support selecting Long.

In original-first randomized triples, I preferred Long on 0080 and 0099,
Joint 8 on 0053 and 0091. Cori's emphasis on “every day” and the height of
“Latin” remain stronger. The pause and breath after “eyes” sounded natural.
“Circle” sounded closer to “sickle” in both and “kite” sounded like “quite”.
I heard no obvious clicks or loops. The voice is recognizable but the original
has more variation and clearer consonants.

## Pronunciation and final comparison

In new sentences, “envelope” sounded like the verb and “drew” sounded like
“chew”. Use the other UK dictionary entries for the noun and for “drew”,
and extend the noun correction to “envelopes”. On five changed anonymous
pairs I preferred all five corrections. The control “enveloped” was unchanged.
I also heard both corrections on standalone CPU playback. The chapter
reading of “drew” improved, while “kite” remained problematic.

In a fresh joint alignment, Joint 8 and the final CLI scored 5.32 and
5.21 dB, 96.20 and 94.89 cents, and 30 and 20 ms. Mean word error fell
from 39.14 to 31.82 ms. Across 32 passage medians, mel improved on 20,
mean change −.101 dB, descriptive 95% paired interval [−.198, −.003].
Pitch improved on 15, mean change −1.77 cents [−6.19, +2.63]. Gap MAE
increased from 15.13 to 15.37 ms. The dictionary adjustment alone changed
Long from 5.20 to 5.21 dB, with no change to pooled median pitch.
Only 0091 changed materially. PCM in 0033 differed by at most one unit.

The 16-sentence stream generated 57.68 seconds in 8.17 seconds including
startup. Cold first output took 4.24 seconds. Warm median first chunk took
60.26 ms, real-time factor .060 and peak decoder block discrepancy 1.07
PCM units.

## Reproduction

Use [the lab setup](../../docs/control-lab.md), Bash and fresh local destinations.
Reuse existing frozen test-semantics-joint8 and test-neighbors-duration
renders or build the latter with [the word experiments](neural-prominence.md).

```bash
w=local/cori-speech
base="$w/semantics/joint8/attention.pt"
python -m training.fit.segment_trials "$base" "$w/seg-fit"
python -m training.fit.segment_trials "$base" "$w/seg-long" --modes wide --seeds 364 365 366 367 --epochs 40
for k in stress context wide; do
    python -m experiments.evaluation.reading_trials "$w/seg-fit/$k/attention.pt" "$w/test-seg-$k"
done
python -m experiments.evaluation.reading_trials "$w/seg-long/wide/attention.pt" "$w/test-seg-long"
python -m experiments.evaluation.reading_trials "$w/seg-long/diction/attention.pt" "$w/test-seg-diction"
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/seg-read" "$models" \
    "$w"/test-{semantics-joint8,neighbors-duration,seg-stress,seg-context,seg-wide,seg-long}
python -m experiments.evaluation.reading_alignment "$w/seg-final" "$models" "$w"/test-{semantics-joint8,seg-long,seg-diction}
python -m experiments.evaluation.paired_readings "$w/seg-final" test-semantics-joint8
python -m experiments.neural.colour_playback local/seg-book "$w"/test-{semantics-joint8,seg-long} --seed 14106234618354658502
for suite in segments segments-check nouns; do
    out=local/listen-$suite
    first=semantics/joint8
    case "$suite" in
        segments) trials="seg-fit/wide/14065542943819593361 seg-long/wide/14890070550651052559" ;;
        segments-check) trials="seg-long/wide/5543519134414820642" ;;
        nouns) first=seg-long/wide; trials="seg-long/diction/1902081864541822259" ;;
    esac
    prompts=experiments/protocols/modern-$suite.json
    python -m experiments.evaluation.modern_readings "$out/base" attention --models "$w/$first" --prompts "$prompts"
    for pair in $trials; do
        seed=${pair##*/}
        python -m experiments.evaluation.modern_readings "$out/$seed" attention --models "$w/${pair%/*}" --prompts "$prompts"
        python -m experiments.evaluation.listening_pairs "$out"/{base,"$seed"}/attention "$out/blind-$seed" --seed "$seed"
    done
done
cp "$w/seg-long/diction/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/seg-stream --prompts experiments/protocols/modern-segments-check.json
```
