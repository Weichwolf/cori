# Upper register transfer and spontaneous use

Keep Inverted as the default. The acoustic extension can render high
commands. Predicting when Cori uses them remains difficult. All weights,
controls, audio and predictions stay local.

## Training

Use complete inventory clauses from training chapters only. Keep tracks
with number modulo five equal to four for internal selection. The base
reader has already seen this inventory. Exclude development chapters
and locked excerpts. Prefilter clips with four mel frames showing stronger
energy near 400–600 Hz than below 320 Hz. Measure F0 at mel frame times
on the 16 kHz originals using Praat autocorrelation at 85–620 Hz and
cross-correlation at 100–650 Hz. Keep aligned vowel points above 390 Hz
with less than 50 cents disagreement, stronger mel energy near the
fundamental than the possible subharmonic and at least four eligible
points per clause. This reduces octave ambiguity but does not prove
every label. The filter favours prominent fundamentals.

Predict spectra with [Hold](neural-inflection.md) and measured phone
lengths and pitch for the training reconstruction task. Freeze the
reader. Learn frame-local residuals against 22.05 kHz inventory log
mel. Among points above 398 Hz, use 1,164 from 118 clauses for fitting
and 323 from 50 for selection. Only 75 and 14 respectively exceed 520 Hz.
The residual ramps up at 398–426 Hz and follows predicted voicing.
The original scalar pitch channel continues above the held top band.

Bands and Wide use 25 new Gaussian pitch bands plus all 80 parent mel
channels. The other networks share a predictor across frequencies.
They see five local channels, distance to the nearest harmonic, frequency,
pitch and level. All use two SiLU hidden layers, a zero-initialized last
layer, AdamW .006, gradient clipping at one, 256 sampled frames per
update, smooth L1 beta .5 and optional loss on adjacent spectral
differences. Seeds 771–773. Select steps by mean absolute log mel error
above 420 Hz plus half the corresponding adjacent difference error.
Three fits took 3.2–3.6 seconds per setting on the RTX 3060 with 45 MiB
peak allocated for fitting. Data extraction and decoding are additional.

| Model | Width | Difference weight | Error above 420 Hz at 0/10/30/100/300/600 | Selected step |
|---|---:|---:|---|---:|
| Bands |64|0|1.091/.919/.878/.857/.861/.911|100|
| Wide |192|.5|1.091/.891/.876/.852/.888/.953|100|
| Shared |32|0|1.091/1.105/.960/.900/.889/.880|600|
| Edge |32|.5|1.091/1.003/.924/.901/.895/.886|600|
| Large |64|.5|1.091/1.063/.932/.901/.889/.878|600|

## Decoded transfer

Repeat the controlled sentence sweep with ten targets between 320 and
560 Hz on eight novel prompts. At 440 Hz all three Large fits achieved
100% within 100 cents at 695 strongly voiced points. At 520 Hz they
achieved 99.1–99.4%. At 560 Hz they achieved 98.6–98.8%. Hold achieved
0.6%, 0% and 0%. Checkpoint selection for further probes favours
transfer and uses the first seed. All heads preserve the parent mel
exactly at 320 and 380 Hz.

Test two smooth rises per sentence from 260 to 520 Hz using squared
sine phase. Compare with the separate internal reconstruction on
recorded training clocks. Count unvoiced output as a miss. The
denominator counts frames, which are strongly correlated within clauses.

| Within 100 cents | Hold | Bands 771 | Large 771 |
|---|---:|---:|---:|
| Changing commands above 420 Hz |5/351|346/351|350/351|
| Changing commands at or below 420 Hz |317/344|338/344|339/344|
| Internal reconstruction above 420 Hz |5/186|171/186|179/186|
| Internal reconstruction 390–420 Hz |138/197|189/197|188/197|

I heard the sweeps and compared level-matched training originals,
Hold and Large. The meeting question can now reach a much higher
register. The high sustained tones are thin. “My dear madam” is
distorted in both reconstructions. In “your legs” and “this one” the
lift is audible, but consonants and transitions remain artificial.
Accurate pitch transfer alone is insufficient for voice identity.

## Text-only activation

No observed timing or pitch enters this test. On 28 fresh prompts
the ordinary and boosted readers peaked at 315 and 330 Hz respectively
among predicted voiced frames. Adding Large left all 56 waveforms
unchanged in the paired GPU runs.

Train a second network on the [register](neural-modes.md) text features
with wider Praat autocorrelation targets for the median and 90th
percentile of vowel pitch in 10,554 turns. Only 45 turns exceeded
420 Hz at the 90th percentile, seven of them among 2,896 internal
selection turns. Each output predicts conditional quantiles .5, .8
and .95 using pinball loss in units of 300 cents. One 64-unit SiLU
layer, dropout .3, full batches, AdamW .005 and gradient norm limit one.
Seeds 781–784. Four fits take 1.2–1.9 seconds.

| Inputs | Selection loss at 10/30/60/120/240 | Selected step |
|---|---|---:|
| Reporting flags |.243/.179/.168/.165/.164|240|
| Add BERT focus |.190/.167/.160/.157/.158|120|
| Also pool neighbours |.191/.165/.159/.157/.162|120|

Use focus predictions to raise the register of quotes with explicit
projected speech verbs. Limit the change to one octave and the raised
pitch to 550 Hz. Preserve the existing word contour. Freeze all four
sets of controls and audio before scoring the 15 calls on internal
selection chapters. These are repeated exploratory comparisons.

| Model | Median pitch MAE, cents | Upper pitch MAE, cents | Turns above 420 Hz |
|---|---:|---:|---:|
| Inverted |335|387|0|
| Median |339|339|0|
| Upper |488|424|1|
| Strong |773|708|8|
| Recording | | |1|

I compared matched originals and all four readers. “To the right” and
“Not begun” benefit from lift. “Stop” is low and firm in the recording
but shrill in Strong. “Do not ask me” is overplayed. On new text
“Get out now” gains urgency and loses some of the speaker's character.
CPU Strong full and streaming playback were intelligible. Streaming
changed the pause before “she shouted”. The text predictor cannot yet
choose the right delivery. Next test relative pitch against neighbouring
narration and include low emphatic calls as counterexamples.

## Reproduction

Use the same Inverted and Direct checkpoints as the register study.
The targets script needs the register data file, which can be generated
with experiments/neural/register_data.py. Use a fresh output folder.

```bash
. local/env.sh
p=local/upper-replay
mkdir "$p"
python -m experiments.neural.upper_data "$p"
python -m experiments.neural.upper_trials "$p"
python -m experiments.neural.upper_probe "$p" bands wide shared edge large
python -m experiments.neural.upper_transfer "$p"
python -m experiments.neural.upper_readings "$p" local/register/direct
python -m experiments.neural.upper_targets "$p" local/register
python -m experiments.neural.upper_pitch "$p"
python -m experiments.neural.upper_calls "$p"
python -m experiments.neural.upper_score "$p"
t='“Get out now!” she shouted.'
for m in median upper strong; do
  ./cori.py attention "$t" --models "$p/$m" -o "$p/$m.wav"
done
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/strong" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/strong" -o "$p/stream.wav"
```
