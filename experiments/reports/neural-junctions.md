# Joint supervision at punctuation

Keep [Sentence Mark](neural-punctuation.md). Training a shared representation
for pause duration and the acoustic events around it made small changes to
rendered comma timing. The validation ranking changed between seed groups.
Blind listening gave no reason to scale this loss.

## Experiment

Fit 17,828 printed boundaries from inventory clips with matching words.
Use complete punctuation-bounded units in their sentence context and the
same frozen BERT mark and lexical features as Sentence Mark. Hold out 577
boundaries including 404 commas on tracks 5, 110, 211 and 326. A common
hidden layer predicts 33 gap logits and six auxiliary quantities.

* Single uses only the gap loss, squared CDF distance plus 0.2 cross entropy.
* Peaks adds smooth L1 on the 80th percentiles of voiced pitch and frame
  power in each adjacent word. Use five times log pitch relative to 194 Hz
  and dB relative to −20 dBFS divided by six. Mask missing observations and
  require three voiced frames for pitch.
* Air adds binary cross entropy for activity in each gap half. Exclude
  60 ms at both edges, then look for four unvoiced frames above −56 dBFS
  in any five consecutive 10 ms frames. This can include background noise
  and miss quiet breaths. Just 22 early and five late halves were positive
  in validation. The absolute threshold is sensitive to recording level.
* Joint combines both auxiliary losses. Wide doubles the hidden width to 128.

Use the same initialization and example order across the 64-unit arms.
AdamW, dropout, batch size, learning rate and epoch checks follow Sentence
Mark. Select by validation comma MAE of four averaged probability distributions.
Keep full heads for inspection and export only the gap logits. Playback
uses the existing independent pitch and breath decoders. This isolates the
effect of sharing training signals on pause duration. Direct acoustic
control using the six extra outputs remains untested.

| Model | Seeds | Comma MAE at epochs 4 / 12 / 24 / 32 in ms | Best epoch | Best ms |
|---|---|---|---:|---:|
| Single | 451–454 | 95.73 / 92.06 / 90.71 / 92.16 | 16 | 90.50 |
| Peaks | 451–454 | 96.11 / 92.35 / 91.32 / 92.50 | 24 | 91.32 |
| Air | 451–454 | 96.34 / 91.99 / 90.26 / 92.57 | 24 | 90.26 |
| Joint | 451–454 | 96.68 / 92.37 / 90.94 / 92.36 | 24 | 90.94 |
| Wide | 451–454 | 94.21 / 92.30 / 91.24 / 91.33 | 24 | 91.24 |
| Single | 455–458 | 96.44 / 91.35 / 91.83 / 91.85 | 12 | 91.35 |
| Air | 455–458 | 96.90 / 92.11 / 92.34 / 92.46 | 12 | 92.11 |
| Joint | 455–458 | 97.04 / 91.87 / 91.76 / 91.82 | 24 | 91.76 |
| Wide | 455–458 | 95.92 / 90.51 / 92.06 / 92.62 | 12 | 90.51 |

The RTX 3060 took 1.38–1.82 s per 32-epoch fit with cached inputs.
Peak allocated memory was 90–91 MiB in the fitting process. Feature
extraction ran separately. There were 61,223 or 122,407 trainable parameters
per seed. Joint at epoch 24 scored 180.91 cents and 3.26 dB on adjacent
peaks in the first group. Its activity Brier score of 0.0243 exceeds the
0.0234 error of always predicting zero. Low prevalence makes a low absolute
score easy to obtain. Avoid treating this head as a reliable breath detector.

## Development playback

Freeze 32 text-only readings per candidate before scoring against chapter
six. Use the first seed group for Air and Joint and the selected Sentence
Mark for comparison. Align all 859 words together. The 58 commas and 827
interword boundaries include gaps of zero length. Report absolute gap
errors and medians for mel distance and pitch.

| Reader | Comma mean / P90 ms | All gaps mean ms | Mel dB | Pitch cents | Voiced coverage | Adjacent level error dB |
|---|---|---:|---:|---:|---:|---:|
| Sentence Mark | 82.76 / 183 | 14.85 | 5.18 | 95.67 | 88.99% | 2.951 |
| Air | 78.79 / 170 | 14.57 | 5.21 | 94.89 | 88.86% | 2.993 |
| Joint | 79.83 / 173 | 14.64 | 5.17 | 94.89 | 88.92% | 2.976 |

All three had 20 ms median and 80 ms P90 word duration error and three
new gaps over 35 ms. Paired 95% passage bootstrap intervals for all-gap
MAE changes were [−0.65, +0.06] ms and [−0.71, +0.30] ms respectively.
Mel and pitch intervals also included zero. Air worsened adjacent word
level error by 0.042 dB [0.002, 0.083]. This repeatedly used chapter
cannot establish quality on untouched prose.

I heard the original first and the two synthetic readings in randomized
order. In 0046 Air left slightly more room in the list after Orlando and
Robin Hood. Both readings still ran the names together compared with Cori
(seed 608231065789620878). In 0036 Joint rushed “and, though” and lost
the isolated emphasis on “and”. In 0064 both versions paused much too long
before “do” after Victor and barely changed character for the father's
speech (seed 13354174227867945661). No obvious clicks or looping. CPU
playback of Joint on the reflection sentence was clear.

On twelve fresh, level-matched pairs per candidate I preferred Air three
times, Sentence Mark three times and tied six. For Joint the counts were
two, four and six. Both candidates sounded a little better on the tapping
sound. The aside about the grandmother flowed better in the parent. The
coat question sounded hurried throughout. These are small, repeated
single-listener comparisons. Four Air pairs and three Joint pairs were
identical. I initially expressed a preference on three identical Air pairs.
The listening tool now records exact matches after level matching and
PCM quantization in the hidden answer key. Count all such pairs as ties.

## Reproduction

Use the [lab setup](../../docs/control-lab.md) with fresh output paths. The two
original screens shared cached features. These commands recompute them.

```bash
w=local/cori-speech
python -u experiments/neural/junction_trials.py "$w/junction"
python -u experiments/neural/junction_trials.py "$w/junctionB" --modes single air joint wide --seeds 455 456 457 458
for n in base air joint
do
  m="$w/junction/$n"
  if [[ "$n" == base ]]; then m="$w/punctS/selected"; fi
  python -m experiments.evaluation.modern_readings "local/junction-modern/$n" attention --models "$m" --prompts experiments/protocols/modern-junctions.json
  python -m experiments.evaluation.reading_trials "$m/attention.pt" "$w/test-j$n"
done
python -m experiments.evaluation.listening_pairs local/junction-modern/{base,air}/attention local/junction-blind-air --seed 4746878479332581956
python -m experiments.evaluation.listening_pairs local/junction-modern/{base,joint}/attention local/junction-blind-joint --seed 709243340573487807
python -m experiments.evaluation.reading_alignment "$w/junction-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-j{base,air,joint}
python -m experiments.neural.printed_scores "$w/junction-read"
python -m experiments.neural.level_scores "$w/junction-read" test-jbase
python -m experiments.evaluation.paired_readings "$w/junction-read" test-jbase
python -m experiments.neural.colour_playback local/junction-book-air "$w"/test-j{base,air} --seed 608231065789620878
python -m experiments.neural.colour_playback local/junction-book-joint "$w"/test-j{base,joint} --seed 13354174227867945661
CUDA_VISIBLE_DEVICES='' ./cori.py attention "As the screen went dark, I could see my own reflection." --models "$w/junction/joint" -o local/junction-cpu.wav
```
