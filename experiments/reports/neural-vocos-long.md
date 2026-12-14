# Longer training for text-derived Vocos features

## Design

Keep the Vocos Anchor checkpoint and waveform decoder fixed. Add a
384-channel acoustic network (10,775,891 trainable parameters) with
five residual convolution blocks predicting corrections to log pitch,
voicing logits and energy. The existing acoustic decoder receives those
updated controls. Seven more residual blocks take that spectrum and
the new text features to correct the 80 log Mel bands. Both output
projections start at zero. Explicit corrections are bounded by 0.6
in the model's log-pitch scale, 2 in voicing logit, 0.6 in energy
and 1.5 in each Mel channel. Phone timing stays fixed.

Give every eligible sentence or punctuation-bounded unit one visit per
epoch, shuffled in length buckets. Aligned phones and durations are
available in training. All pitch, voicing, energy and spectral inputs
to the new network come from model predictions. Measured trajectories
only supply loss targets. The aligned inventory omits the extra text
prominence input, which remains enabled for free speech.

The four-book dash-joins inventory supplies 9,626 units plus 311
validation units from tracks 5, 110, 211 and 326. The Secret Agent,
Seacole and Moving Picture Girls add 3,722, 1,436 and 2,825 training
units. Total fitting time is 23.744 hours per epoch, with 0.468 hours
for internal validation. This validation monitors the continuation.
The historical parent has its own training history. The independent
text-only evaluation uses reserved development chapters.

Seed 1701, 6,144 padded frames per batch, BF16 convolutions, AdamW with
gradient norm clipping at 1, 500 updates of warmup and cosine decay
from 0.00018 to 0.000018 over 80 epochs. Track a weighted sum of
per-unit errors on all 311 validation units. The terms are Mel L1,
adjacent difference L1, mismatch in per-band mean absolute movement,
mismatch in mean absolute spectral curvature, voiced log-pitch L1,
voicing binary cross entropy and energy L1. Weights are 1, .20, .32,
.12, .32, .14 and .18. Movement, curvature and adjacent differences
use active frames only. Track the lowest validation score including
the untrained start, alongside fixed epoch snapshots. This criterion
can reward added roughness, so confirm by listening.

## Reproduction

Use the [Anchor assets](../../docs/readers.md), prepared dash-joins and
catalogue inventory directories. Compute Moving Picture Girls spectra
once if absent. All acoustic data stays under local/.

```bash
. local/env.sh
i=local/cori-speech/catalog-92/sources/moving-pictures/inventory
test -d "$i/mel22" || python -m training.corpus.reading_data "$i" "$i/clause-units.json" "$i/mel22"
r=local/acoustic-detail
python -m experiments.neural.vocos_long "$r" --prepare
python -u -m experiments.neural.vocos_long "$r" --stop-after 15 | tee "$r/train.log"
python -u -m experiments.neural.vocos_long "$r" --name contour256 --width 256 --contour --epochs 60 | tee "$r/contour.log"
```

Use --resume with the same arguments after an interruption to restore
the last completed epoch, optimizer and CUDA random state. Keep each
new trial in a separate directory.

## Saved controls

```bash
r=local/acoustic-detail
CUDA_VISIBLE_DEVICES='' python -m inference.vocos_controls export "$r/joint384/epoch-1.pt" \
    '“Keep walking,” her mother whispered. “Do not turn around. We are nearly home.”' "$r/test.pt"
python -m inference.vocos_controls render "$r/test.pt" "$r/test.wav"
```

The CPU export holds predicted Hz, voicing probability, model energy
and log Mel per 256 samples at 22,050 Hz, plus breath spectra, seed,
mix envelope, gain and pause edits. It includes the adapted Vocos
projection and air network weights. Replay uses the local base Vocos
weights without loading the reader, lexicon, text or any recorded PCM.
The Mel already encodes the three explicit controls, so changing Hz
alone in this file will not repitch the waveform. A separate renderer
can use the explicit controls. The test above spans three windows and
a shortened pause and reproduces identical PCM in a separate process.

## Learning curves

Joint used the 80-epoch schedule above. SIGTERM interrupted epoch 16.
Recovered epoch 15 from the optimizer checkpoint and stopped this arm
after ten consecutive epochs without improvement over epoch 5.
The reproduction command stops at the same point. The first 15 epochs
took 1,332 s on an RTX 3060. In a diagnostic on the 311 units, the
mean of per-unit median absolute pitch increment errors rose from
23.21 cents at baseline to 26.16 at epoch 5 and 34.46 at epoch 10.

For Contour, start again from the same Anchor with 256 channels
(4,824,787 parameters), seed and batch sequence. Apply 25% channel
dropout across the unit to projected text and spectrum features and
25% dropout in the residual blocks. Reduce movement and curvature
weights to .08 and .04. Add .45 for pitch interval error at lags of
1, 4 and 12 frames within continuous voiced regions and .16 for
within-unit pitch standard deviation error. Use the same peak learning
rate with 60 epochs of cosine decay. All 81,148 updates finished in
4,099 s. The two jobs briefly overlapped. The change combines several
interventions. Compare validation objectives within each arm only.

| Model | Epoch | Training Mel | Validation Mel | Validation pitch | Validation objective |
|---|---:|---:|---:|---:|---:|
| Joint |0| — |.67131|.45158|1.05291|
| Joint |1|.72448|.68319|.44175|.99146|
| Joint |5|.68325|.67434|.43871|.97798|
| Joint |10|.61714|.69079|.44224|.99742|
| Joint |15|.56648|.70699|.45017|1.01775|
| Contour |0| — |.67131|.45158|1.13572|
| Contour |7|.68919|.66488|.43399|1.10020|
| Contour |12|.67184|.66197|.43712|1.09772|
| Contour |30|.62227|.69116|.43525|1.12984|
| Contour |60|.58973|.70095|.43519|1.14239|

Mel is natural log magnitude and pitch is five times log frequency
relative to 194 Hz. Training includes dropout. Validation uses the
same units at every checkpoint. Both runs show overfitting.

## Explicit controls and decoded speech

On all 311 aligned units measure the mean of per-unit median absolute
pitch and pitch increment errors, and mean absolute energy error on
voiced frames. Separately pass measured Mel and predicted Mel through
the same decoder on every tenth validation unit of at least 120 frames
with sufficient harmonic speech (31 units). Compare the resulting audio
to the measured-Mel reconstruction on shared harmonic frames as in the
[excitation study](neural-voiced-excitation.md). This isolates acoustic
prediction with aligned timing. It is an internal diagnostic.

| Model | Hz contour error (cents) | Increment error (cents) | Energy error | Decoded Mel error (dB) | HNR error (dB) |
|---|---:|---:|---:|---:|---:|
| Anchor |118.28|23.21|.1586|6.72|3.96|
| Joint 5 |116.03|26.16|.1525|6.55|4.85|
| Joint 15 |118.85|39.20|.1569|6.86|3.93|
| Contour 12 |114.67|22.02|.1518|6.55|4.75|
| Contour 60 |113.75|25.31|.1530|6.93|4.15|

## Reserved text and listening

Commit 716d47b fixed 10 Moving Picture Girls and 17 Scarlet Letter
paragraphs before scoring. Both books' test chapters were excluded
before training. Exclude text already present in earlier panels. Rank
12–95 word paragraphs per section by SHA-256 of
`acoustic-detail-{track}-{index}`, taking two per available Moving
section and one per Scarlet section. Freeze all 135 outputs
from text before accessing references. Verified hashes, equal gain and
identical phone clocks. Only the text prominence column differed in
the saved input frames. The accent model uses predicted pitch.
Missing endpoints excluded 822-043, 822-051, 618-024 and 623-015,
low coverage excluded 821-022 and 823-037, and 624-010 had mismatched
reference alignment. After the Scarlet scoring process was interrupted,
reused the completed alignments and verified frozen audio to finish.

Medians below use 148 and 348 words, 859 and 1,951 shared pitch points,
326 and 740 shared strong HNR points. Word duration medians were
23.52 and 22.49 ms for all models.

| Model | Moving Mel dB | Pitch cents | HNR error dB | Scarlet Mel dB | Pitch cents | HNR error dB |
|---|---:|---:|---:|---:|---:|---:|
| Anchor |5.781|121.54|3.87|5.530|88.80|3.55|
| Joint 5 |5.894|126.73|5.95|5.574|91.14|4.44|
| Joint 15 |5.994|143.16|4.15|5.559|92.35|3.80|
| Contour 12 |5.860|123.71|5.34|5.563|91.14|4.28|
| Contour 60 |5.984|150.64|4.47|5.553|96.20|3.68|

I compared level-matched originals to Anchor and both Contour snapshots
at the largest word errors of epoch 60 in the best and worst passage
changes for Contour 12 and the highest mean error at epoch 60 per
book. In 821-015 the sustained vowels remain uniformly bright. The
breath and pause before the title in 825-060 sound overlong. In
825-064 the recording has a buoyant rising question, and reverses the
printed “been definitely” word order. The readers sound comparatively
flat. In 612-018 the timbre is close on “battle”, but the breath and
emphasis on “victory” differ. In 625-017 the consonants in “weird old”
run together. In 609-025 I also heard both Joint snapshots. All five
miss Pearl's high, animated second “Tell me!”. No obvious clicks or
unintended looping in these clips.

On six shuffled, level-matched prompts the final comparison yielded
weak preferences for Contour 12 on the mother and train, Contour 60
on the whispered instruction and question, and Anchor on the fields
and lift. All remained normally voiced on “Keep walking”. This is one
listener with repeated exposure to the prompts. Earlier comparisons
also gave mixed preferences. The first two-way shuffle happened to
put epoch 1 first in all six pairs. Fragmented input reproduced PCM
exactly on the dialogue test. On one warmed CPU thread 25.98 s of
speech took 4.62 s with Anchor, 5.06 s at Contour 12 and 5.07 s at 60.

Keep Vocos Anchor. The slightly better explicit control predictions
on aligned phones do not reliably reach the waveform on unseen text.
In particular, matching a scalar measure of spectral variation can
coexist with excessive pitch jitter. On the same six free texts, compare the predicted pitch with Praat
F0 measured on the rendered audio at frame centres before pause edits.
Keep 918 of 2,269 frames where all five models have voicing probability
at least .8 and a detected pitch. All 30 complete replays reproduced
identical PCM including the pause schedule.

| Model | Median absolute difference (cents) | P90 (cents) |
|---|---:|---:|
| Anchor |19.92|58.74|
| Joint 5 |28.21|90.82|
| Joint 15 |44.30|139.09|
| Contour 12 |31.42|113.50|
| Contour 60 |51.17|157.00|

These differences measure control tracking, not pitch error against
Cori. They include spectral prediction, decoding and estimator errors.
The decoder weights are identical. Longer training can give the Mel
correction a path to override the explicit pitch control. Test an
explicit pitch consistency objective through the frozen waveform
decoder before further scaling.

## Evaluation commands

```bash
. local/env.sh
r=local/acoustic-detail
python -m experiments.evaluation.vocos_controls "$r/data.pt" "$r/final-controls" "$r/joint384"/epoch-{5,15}.pt "$r/contour256"/{best,epoch-60}.pt
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.vocos_tracking "$r/joint384"/epoch-{5,15}.pt "$r/contour256"/{best,epoch-60}.pt
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.vocos_long "$r/last" "$r/contour256"/{best,epoch-60}.pt --seed 1819
opts=(--model anchor local/cori-speech/neural/vocos-anchor.pt --model joint "$r/joint384/best.pt" --model late "$r/joint384/epoch-15.pt" --model contour "$r/contour256/best.pt" --model final "$r/contour256/epoch-60.pt")
for stage in freeze score; do
 for e in moving-pictures scarlet-letter; do
  b=$e
  if [[ $e == scarlet-letter ]];then b=$e-v2;fi
  src=local/cori-speech/catalog-92/sources/$b
  flags=(--edition "$e" --protocol "experiments/protocols/$e-acoustic-detail.json")
  if [[ $stage == freeze ]];then
   python -m experiments.evaluation.willows_panel "$src/book.txt" "$r/$e-frozen" "${flags[@]}" --vocoder checkpoint "${opts[@]}"
  else
   mkdir -p "$r/$e-scored/isolated-words"
   python -u -m experiments.evaluation.willows_score "$src" "$r/$e-frozen" "$r/$e-scored" "${flags[@]}" --whisper-model local/whisper-align/small-en --harmonics --accents --mel-breakdown >"$r/$e.log" 2>&1
  fi
 done
done
```
