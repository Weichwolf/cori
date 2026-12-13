# Word duration and local pitch from sentence context

Keep [Joint 8](neural-semantics.md) selected. Word timing improves
substantially in alignment, but the changes sounded rushed too often in
fresh prose. The timing candidate is worth keeping as a research baseline.
The direct pitch correction compresses the speaker's range.

## Design

Freeze text-only predictions for the same 6,824 training and 215 validation
passages as the [word clock experiment](neural-predicted-clock.md), including
Joint 8's predicted breaths. Use 4,296,529 generated frames before accessing
recorded word times and pitch. Count speech frames per word, excluding
silence. Compare the first and second halves of the voiced frames in each
word by mean log pitch. Require at least two voiced frames per half on
both sides. This is an approximation when phones or voicing differ.

Train on 21,036 punctuation-bounded units containing 146,703 words. Hold
out 687 units with 5,032 words on tracks 5, 110, 211 and 326. Padding is
masked in the convolution and loss. All arms see the predicted word
duration, lexical features, clause position and punctuation. Word adds
the BERT layer eight vector of the first piece of each word. Neighbors
adds a residual width-64 convolution across three words. Wide doubles
both hidden widths. No BERT weights change.

Use AdamW at .002, 256 clauses per batch, dropout .25 and seeds 358–361.
The three outputs predict changes to log duration scaled by .2 and to each
half's log pitch scaled by .1. Minimize five times smooth L1 duration error
(beta .10 in natural log units) plus twice smooth L1 pitch error (beta .25
in units of five times natural log frequency). Check epochs 0, 1, 2, 4, 8,
12, 20, 32, 48. The 12-epoch pilot was still improving. Choose the smallest
mean relative validation error across active outputs, averaging over seeds.
Average four model outputs in playback.

| Model | Mean duration MAE ms at 0 / 12 / 20 / 32 / 48 | Half-word pitch MAE cents at the same epochs |
|---|---|---|
| Lexical | 41.44 / 39.08 / 38.82 / 38.53 / 38.29 | 169.12 / 165.64 / 165.56 / 165.22 / 165.01 |
| Word | 41.44 / 34.61 / 34.29 / 34.39 / 34.35 | 169.12 / 160.91 / 159.95 / 159.69 / 160.03 |
| Neighbors | 41.44 / 34.21 / 33.85 / 33.64 / 33.73 | 169.12 / 159.42 / 158.27 / 158.61 / 159.60 |
| Wide | 41.44 / 34.01 / 33.59 / 33.58 / 33.94 | 169.12 / 158.68 / 158.19 / 159.35 / 161.23 |

## Free playback

Clamp log duration changes to ±.30. Round the new total once per word
and allocate frames by largest remainder, keeping at least two frames per
phone. Leave silence lengths unchanged. Interpolate the two pitch changes
at one quarter and three quarters of the word, limit each to about 173
cents and smooth over five frames. The original pitch networks see the
updated clock even when explicit pitch corrections are disabled.

Each arm generated 32 chapter-six readings before joint alignment. All
matched 859 words. Report pooled median mel and pitch error and absolute
word duration errors. Span is median within-passage P90 minus P10.
Reference span was 743 cents.

| Reader | Epoch | Mel dB | Pitch cents | Span cents | Word median / mean / P90 ms |
|---|---:|---:|---:|---:|---|
| Joint 8 | — | 5.32 | 96.20 | 633 | 30 / 39.10 / 90 |
| Word both | 20 | 5.29 | 100.10 | 576 | 20 / 32.86 / 80 |
| Neighbors both | 32 | 5.33 | 98.95 | 584 | 20 / 32.49 / 80 |
| Wide both | 20 | 5.35 | 98.95 | 583 | 20 / 32.61 / 80 |
| Neighbors pitch | 20 | 5.35 | 101.27 | 565 | 30 / 39.55 / 90 |
| Neighbors duration | 32 | 5.29 | 93.60 | 638 | 20 / 33.05 / 80 |

The duration variant improved 18 passage medians for each acoustic metric.
Mean paired differences were −.028 dB [−.111, +.054] and −1.93 cents
[−5.61, +1.77]. The descriptive 95% intervals span zero. The chapter
has been reused for development. Timing improvements warrant a separate
comparison against natural variation on independent chapters.

In a second alignment, halve the log correction or give vowels three
times the adjustment weight. In a third, subtract the log ratio of
adjusted to original speech time per clause before clamping and rounding.
This restores the median passage length ratio from .970 to .987.

| Timing option | Mel dB | Pitch cents | Word median / mean ms |
|---|---:|---:|---|
| Half | 5.32 | 94.63 | 30 / 34.85 |
| Vowel | 5.32 | 93.60 | 20 / 32.99 |
| Vowel half | 5.35 | 94.89 | 20 / 34.78 |
| Pace | 5.29 | 97.84 | 20 / 33.38 |
| Pace vowel | 5.31 | 94.63 | 20 / 33.46 |

## Listening

On twelve new level-matched pairs with order concealed, I preferred
Neighbors duration 3 times, Neighbors both 5 and Wide both 5. The shorter
delivery often compressed weak syllables. “Miles and miles” and the
“blue” versus “red” contrast benefited from the joint adjustment. In
“Can you hear that?” both versions still lack a convincing question.
On ten further prompts Vowel and Vowel half each won 5 and Half won 4.
On another ten prompts Pace won 4, Pace vowel won 2 with a tie, and
Neighbors duration won 4. The repeated comparisons use one listener.

In original-first triples I preferred Neighbors duration on 0004 and 0068,
Joint 8 on 0036 and 0046. The order happened to put Joint 8 first on all
four. The correction made “marriage” clearer but hurried the list of
names in 0046. Neither version gave “and” the space it had in 0036.
Breaths were audible and I heard no clear clicks or looping. Both versions
still sound more uniform and less expressive than Cori.

The journey prompt revealed a missing final nasal in both spellings of
travelling. The dictionary has three -ing entries ending at /ɪ/, including
tooting. Restore /ŋ/ for these specific truncated endings. I heard the
corrected words in CPU and GPU playback. This change follows the study.
The inventory has two occurrences of the travel forms so new training
runs can differ slightly. No chapter-six script contains these travel forms.

## Reproduction

Use the [lab setup](../../docs/control-lab.md) and local Joint 8. Use fresh directories
and retain the existing test-semantics-joint8 readings. The timing-only
candidate can be heard with the attention engine and --models pointing at
the neighbors-duration directory.

```bash
w=local/cori-speech
r="$w/prom-long"
python -m training.fit.prominence_trials "$w/semantics/joint8/attention.pt" "$r"
for n in neighbors-{both,duration,pitch} wide-both word-both half vowel vowel-half pace pace-vowel; do
    python -m experiments.evaluation.reading_trials "$r/$n/attention.pt" "$w/test-$n"
done
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/prom-read" "$models" \
    "$w"/test-{semantics-joint8,neighbors-both,neighbors-duration,neighbors-pitch,wide-both,word-both}
python -m experiments.evaluation.reading_alignment "$w/prom-check" "$models" \
    "$w"/test-{semantics-joint8,neighbors-duration,vowel,half,vowel-half}
python -m experiments.evaluation.reading_alignment "$w/pace-read" "$models" \
    "$w"/test-{semantics-joint8,neighbors-duration,pace,pace-vowel}
python -m experiments.evaluation.paired_readings "$w/prom-read" test-semantics-joint8
python -m experiments.neural.colour_playback local/prom-book "$w"/test-{semantics-joint8,neighbors-duration} --seed 11707852864300467527
for suite in prominence prominence-check pace; do
    case "$suite" in
        prominence) trials="neighbors-both/10489880063944742183 neighbors-duration/7705552919338445273 wide-both/17178132924786782980" ;;
        prominence-check) trials="vowel/9214210460219592209 half/5936570046025994572 vowel-half/4341951452296578473" ;;
        pace) trials="pace/5542481940773725063 pace-vowel/3788245503845327291 neighbors-duration/6648871537057526215" ;;
    esac
    out="local/study-$suite"
    prompts="experiments/protocols/modern-$suite.json"
    python -m experiments.evaluation.modern_readings "$out/base" attention --models "$w/semantics/joint8" --prompts "$prompts"
    for pair in $trials; do
        n=${pair%/*}
        python -m experiments.evaluation.modern_readings "$out/$n" attention --models "$r/$n" --prompts "$prompts"
        python -m experiments.evaluation.listening_pairs "$out"/{base,"$n"}/attention "$out/blind-$n" --seed "${pair#*/}"
    done
done
```
