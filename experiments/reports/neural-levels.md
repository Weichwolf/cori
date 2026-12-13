# Learning changes in word level

Keep Sentence Mark as the default. A small envelope model improves agreement
with recorded word levels across two seeds. Its listening advantage disappears
on a second prompt set. More steps on the same loss look unlikely to close
the gap in phrasing.

## GPU screen

Freeze the Sentence Mark reader and cache aligned predictions once for
21,036 complete inventory units and 687 validation units on tracks 5, 110,
211 and 326. These diagnostics use aligned durations and omit predicted
half-word prominence offsets. The chapter and modern renders below use the
full reader including text-predicted timing and prominence.

A zero-initialized output layer predicts a log gain bounded by ±0.8 from
80 predicted mel channels, word features, stress, two clocks and log energy.
Smooth the correction over five active frames and fade it out in quiet regions.
Frame uses only local input. Phrase adds hidden averages over 9, 41 and 121
frames (about 0.10, 0.48 and 1.40 s). Bands and Wide interpolate 8 and 16
gains respectively over 80 channels. Wide doubles hidden width to 128.

Minimize centred absolute log-mel error plus half the centred frame log
energy error, absolute errors of the 9 and 41 frame moving averages of the
centred log energy difference, 0.25 times absolute level bias and 0.15
times mean square correction. Average errors over active frames within each
unit first. AdamW uses cosine decay from 0.002 to 0.00003 over 1,000 updates.
For each Wide seed, continue from its best checkpoint for 200 updates at
0.0003 decaying to 0.00003 through frozen HiFi-GAN and waveform analysis.
Use BF16 autocast for vocoder training and FP32 for validation. Skip three
edge frames for waveform scores. Select by cost without the correction
penalty on ten fixed validation batches (seed 449), then score all 687 units.

| Model | Added weights | Seed | Step | Mel dB | Frame dB | Short dB | Long dB | Bias dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent | 0 | — | — | 5.998 | 2.987 | 2.197 | 1.233 | 2.314 |
| Frame | 15,105 | 449 | 500 | 6.029 | 2.923 | 2.115 | 1.197 | 1.890 |
| Frame | 15,105 | 450 | 1000 | 6.033 | 2.913 | 2.103 | 1.188 | 1.872 |
| Phrase | 27,393 | 449 | 1000 | 6.033 | 2.914 | 2.101 | 1.182 | 1.848 |
| Phrase | 27,393 | 450 | 750 | 6.033 | 2.908 | 2.095 | 1.176 | 1.891 |
| Bands | 27,848 | 449 | 1000 | 6.020 | 2.915 | 2.097 | 1.178 | 1.829 |
| Bands | 27,848 | 450 | 750 | 6.017 | 2.905 | 2.086 | 1.171 | 1.874 |
| Wide | 89,488 | 449 | 1000 | 6.014 | 2.913 | 2.091 | 1.175 | 1.826 |
| Wide | 89,488 | 450 | 750 | 6.012 | 2.904 | 2.082 | 1.167 | 1.862 |
| Wave parent | 0 | — | — | 6.315 | 2.930 | 2.154 | 1.188 | 2.633 |
| Wave Wide | 89,488 | 449 | 50 | 6.321 | 2.919 | 2.115 | 1.163 | 1.889 |
| Wave Wide | 89,488 | 450 | 150 | 6.319 | 2.900 | 2.098 | 1.157 | 1.923 |

RTX 3060 time excluding preparation and full scoring was 6.42–8.78 s
per mel run (peak 2,214 MiB) and 18.14–18.84 s per waveform run
(3,793 MiB). Quick validation short errors at steps 1/50/250/500/750/1000
were 2.230/2.172/2.152/2.140/2.150/2.138 for Phrase 449 and
2.230/2.219/2.114/2.140/2.122/2.131 for Wide 450. Wave Wide 450
gave 2.169/2.208/2.193/2.184/2.192 at 1/50/100/150/200.

## Text-only development readings

Freeze 32 chapter-six WAVs per candidate before comparing to recordings.
Align all 859 words together within each group. Small differences in parent
scores reflect separate alignments. Body is mean absolute word body level
error. Change is mean absolute first difference of signed body errors across
neighbouring words. Weight passages equally. Report passages with lower
change error and paired 95% intervals for the mean difference from the
group parent (10,000 passage resamples, seed 449). Mel and pitch are
medians. Median duration error was 20 ms throughout.

| Reader | Mel dB | Pitch cents | Body dB | Change dB | Wins | Difference dB |
|---|---:|---:|---:|---:|---:|---|
| Parent | 5.21 | 94.89 | 2.048 | 2.929 | — | — |
| Wide 449 | 5.25 | 94.89 | 1.947 | 2.766 | 25 | [−0.238, −0.086] |
| Wide 450 | 5.22 | 93.60 | 2.003 | 2.814 | 22 | [−0.194, −0.031] |
| Wave Wide 449 | 5.24 | 94.89 | 1.993 | 2.829 | 21 | [−0.178, −0.021] |
| Wave Wide 450 | 5.19 | 94.89 | 1.971 | 2.782 | 24 | [−0.225, −0.066] |
| Parent | 5.18 | 95.67 | 2.051 | 2.959 | — | — |
| Phrase 449 | 5.21 | 94.89 | 1.949 | 2.804 | 24 | [−0.242, −0.066] |
| Phrase 450 | 5.20 | 95.67 | 1.988 | 2.835 | 24 | [−0.209, −0.037] |

Both Phrase runs improved spectral power shape on 31 passages and level
quantiles on all 32. The paired mel intervals included zero. Reusing this
development chapter limits inference about new books. Locked items stayed closed.

## Personal listening

Random order within each level-matched pair. One listener with repeated
exposure to the same parent. Counts describe preferences with substantial
uncertainty. Each set contains twelve new sentences.

| Candidate | Levels wins/losses/ties | Shuffle seed | Expression wins/losses/ties | Shuffle seed |
|---|---|---|---|---|
| Wide 449 | 6/12 wins | 9806403450025647413 | — | — |
| Wave Wide 449 | 6/12 wins | 6627896787280007438 | — | — |
| Wave Wide 450 | 5/12 wins | 7151152239979285320 | — | — |
| Phrase 449 | 9/1/2 | 1314908045910926097 | 4/5/3 | 17511614581603823558 |
| Phrase 450 | 3/7/2 | 17152309473254616222 | 6/3/3 | 7494261013788256706 |

The correction about the old office sometimes sounded more pointed.
The alarm still sounded restrained. The whisper sounded like ordinary
narration. The two versions of the receipt sentence were hard to separate.
No obvious clicks or loops in the samples heard. CPU file and streaming
playback of Phrase 449 were intelligible including the two-sentence taxi prompt.

With the original first and synthetic order hidden, Wave Wide 450
(seed 2165091169323317758) still rushed after “decreased” in 0018,
broke abruptly before “bounding” in 0062 and missed the accent on “oak”
in 0087. Phrase 449 (2465083038478420829) clarified “constantly” slightly
in 0053 but rushed “domestic circle” and missed the breath after “joy”
in 0062. Phrase 450 (15042308770171322975) also compressed “domestic
circle” in 0053. In 0033 both synthetic readings had a similar voice
colour but less variation on “strong and deep” and an erroneous strong
ending in “affectionate”.

Reproduced that ending separately in “She was affectionate and kind,
even when the train was late.” The UK dictionary ties two entries.
Use the weak ending for the matching adjective variants, preserving explicit
choices. Heard the corrected vowel on the default and Phrase 449. All tables
precede this dictionary change. For exact historical renders omit the new
weak adjective block in cori.py. No fitted weights changed.

## Reproduce

Use the [lab setup](../../docs/control-lab.md), fresh output paths and the Sentence
Mark checkpoint. The original runs reused the same aligned cache between
training commands. These commands rebuild it in memory.

```bash
w=local/cori-speech
python -u training/fit/level_trials.py "$w/lmel"
python -u training/fit/level_trials.py "$w/lwave" --wave --modes wide --parent "$w/lmel" --steps 200
python -m experiments.evaluation.reading_trials "$w/punctS/selected/attention.pt" "$w/test-prospect"
for n in base m449 m450 w449 w450 p449 p450
do
  case "$n" in
    base) m="$w/punctS/selected" ;;
    m*) m="$w/lmel/wide${n:1}" ;;
    w*) m="$w/lwave/wide${n:1}" ;;
    p*) m="$w/lmel/phrase${n:1}" ;;
  esac
  python -m experiments.evaluation.modern_readings "local/levels-new/$n" attention --models "$m" --pitch-transfer --prompts experiments/protocols/modern-levels.json
  if [[ "$n" == base || "$n" == p* ]]; then
    python -m experiments.evaluation.modern_readings "local/level-extra/$n" attention --models "$m" --prompts experiments/protocols/modern-expression.json
  fi
  if [[ "$n" != base ]]; then
    python -m experiments.evaluation.reading_trials "$m/attention.pt" "$w/test-lv$n"
  fi
done
python -m experiments.evaluation.reading_alignment "$w/levels-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{prospect,lvm449,lvm450,lvw449,lvw450}
python -m experiments.evaluation.reading_alignment "$w/levels-phrase" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{prospect,lvp449,lvp450}
for group in levels-read levels-phrase
do
  python -m experiments.evaluation.paired_readings "$w/$group" test-prospect
  python -m experiments.neural.level_scores "$w/$group" test-prospect
done
python -m experiments.evaluation.listening_pairs local/levels-new/{base,p449}/attention local/blind-levels --seed 1314908045910926097
python -m experiments.evaluation.listening_pairs local/level-extra/{base,p449}/attention local/blind-expression --seed 17511614581603823558
python -m experiments.neural.colour_playback local/book-levels "$w"/test-{prospect,lvp449} --seed 2465083038478420829
```
