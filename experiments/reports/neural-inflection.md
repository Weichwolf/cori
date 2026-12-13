# Word inflection and the top of the pitch range

Keep Inverted. The strongest evidence for the next experiment comes
from the controlled pitch sweep. The learned acoustic conditioning loses
its pitch bands above the training range. Test extending those bands
with verified high notes before scaling another contour network.

## Controlled transfer

In eight fresh English sentences, force the prominence input to cancel
the predicted contour and supply a constant target. Batch ten targets
per sentence on CUDA. Measure the decoded waveform with Praat at
85–620 Hz on 695 non-silence frames with predicted voicing logit above
two. The median command entering acoustic synthesis matched each target.
Medians below use voiced output points. The success rate counts all
695 points, with unvoiced points counted as misses.

| Target Hz | Inverted median Hz | Within 100 cents | Hold median Hz |
|---:|---:|---:|---:|
|160|160.7|95.7%|160.7|
|200|200.3|98.6%|200.3|
|240|238.0|98.0%|238.0|
|280|281.3|98.7%|281.3|
|320|319.8|97.6%|319.8|
|360|354.1|97.3%|354.1|
|400|388.7|85.2%|389.0|
|440|228.5|0%|388.8|
|480|231.4|0%|388.5|
|520|231.6|0%|388.4|

The last of 64 Gaussian pitch bands is centred at 194 exp(3.6/5),
about 399 Hz. At 440 Hz the nearest activation is already tiny.
The optional hold_top_bin flag caps only the position in the band
calculation. The raw pitch channel still changes. At 440 Hz voiced
support rises from 434 to 670 frames, but only 0.6% of all frames are
within 100 cents. I heard the constant high voice drop into rough,
unstable speech at 440 and 520 Hz. Holding the band kept it high and
thin. These deliberately monotone probes do not establish a listening
advantage in ordinary prose. The default remains unchanged.

Separately reconstruct spectra from training-only contiguous passages
containing both quotes and exclamation marks. Select passages with at
least six reference frames above 420 Hz. Recompute mel spectra from
16 kHz recordings resampled to 22.05 kHz. Across 33 passages and 764
high frames the same vocoder retained measurable voicing on 663, with
635 above 420 Hz and 646 within 100 cents. This is a training diagnostic.
No recorded spectrum or pitch enters any text-only evaluation.

## Learning the shape of a turn

Use the [register study](neural-modes.md) quote layout, adjacent ten
tokens on either side and chapter folds. Keep continuous sentence turns
of up to 24 words, including narration, with at least two measurable
voiced halves. Retain 8,951 turns and 97,445 words. Split voiced speech
frames of each word by rank, requiring two per half. Subtract the mean
pitch over usable halves within each turn. The targets are in 180 cent
units, clipped at four for training. Padding and missing points have
zero weight. Average smooth L1 with beta .4 equally over turns, optionally
adding a penalty on the difference in max-minus-min pitch.

Use the 23 structural and reporting features plus seven position, length
and punctuation cues. Semantic variants append frozen layer-eight BERT
vectors for each word. Compare a SiLU projection with zero or two
residual convolutions. Dropout .25, AdamW .003, gradient norm limit one,
256 turns per batch, seeds 761–763, RTX 3060. Screen on 1,785 turns from
training chapters with number modulo five equal to two, including 151
questions or exclamations. Three runs took 2.86–5.35 seconds per setting,
907 MiB peak allocated during the screen. The table reports ensemble
errors at 300 steps, the common playback budget. Curves use steps
0/20/60/150/300/600.

| Context | Width | Span weight | Shape error curve in cents | Span error at 300 |
|---|---:|---:|---|---:|
| Structural conv |64|0|181/151/144/142/141/139|367|
| BERT linear projection and SiLU |64|0|181/143/133/130/129/128|341|
| BERT conv |64|0|181/138/129/126/125/125|311|
| BERT conv |128|0|181/133/128/126/125/126|334|
| BERT conv |64|.1|181/140/132/129/128/127|252|
| BERT conv |64|.3|181/149/137/136/131/130|240|

Shape uses 64 channels and no span penalty. Span adds weight .3. For
each quote obtain predicted voicing and pitch from the parent, centre
the target minus parent differences over measurable halves and scale
down uniformly if any correction exceeds 300 cents. Interpolate between
half centres and smooth over five frames. Use only text at inference.

## Frozen waveform comparisons

Use 18 screening fits, 36 contour refits and 20 Direct register refits.
On the 39 training calls, hold out each chapter fold from both additions.
The underlying reader has seen these chapters. On separate development
chapters refit contours on the complete training split and apply them to
all eligible quotes on Inverted. Freeze controls and audio before scoring.
Keep voiced halves shared by the reference and all three readings.
Report mean absolute errors in cents per turn. Shape error removes
the mean difference. Peak hit is the fraction of multiword turns whose
highest measured half falls on the same word as the reference.

| Panel | Model | Absolute | Shape | Span | Multiword peak hit |
|---|---|---:|---:|---:|---:|
|39 calls|Direct|285|160|273|44%|
| |Shape|301|186|297|44%|
| |Span|291|170|268|40%|
|53 development quotes|Inverted|234|154|242|49%|
| |Shape|236|151|328|47%|
| |Span|233|152|251|32%|

The apparent improvement in development shape is uncertain. Paired
95% intervals from 10,000 chapter bootstrap draws (seed 766) are
[−24, 21] and [−15, 13] cents, with only four chapters. Shape reduces
the average generated span from 667 to 527 cents. At a common 85 Hz
floor, raising the ceiling from 420 to 620 Hz reveals 118 frames above
420 Hz in eight recorded calls and six in two recorded development
quotes. No synthetic reading had such frames in those turns. Recomputing
both sides on common support raises Direct absolute error from 285 to
364 cents on calls. Very high pitch estimates may include octave errors.

I heard level-matched originals and all three readings for the best and
worst shape differences. “Stop” still lacks the piercing attack, “I swear”
moves into “by the sun” too quickly, and “I wish” misses the rise on
“wish”. “Wiped out” lacks the space between the two words. “Who's there”
is whispered in the original and normally voiced in every model. The
short excerpt around “any girl” starts inside a word. This is a panel
cut, so it cannot diagnose a synthesis click.

On eight new anonymous pairs Shape won two, lost two and tied four.
Span won three, lost three and tied twice. I preferred a side in four
of four identical Shape controls and three of four Span controls.
The judgments do not establish a preference. “Blue cable” and “red one”
lack a clear contrast in several readings. CPU Shape full and streaming
both read the meeting question clearly, with a slightly longer stream.
I heard no obvious loops. No streaming test of late attribution was
included in this panel.

## Quiet speech audit

Search complete training passages for quiet cues outside quotes. Of
six hits, 338-0032 describes a quiet action. I heard the other five.
“Good dog” is soft and airy, “I am satisfied” sounds more menacing,
and the hoarse request for gruel has rough, audible voicing. These are
different ways of reading quietly. Separately rank 3,738 training quotes
with at least 24 vowel frames by median periodicity times voiced fraction.
I heard the lowest twelve. They include low rough speech, emphatic
high calls like “Good heavens” and brief interjections. Low measured
periodicity alone is unreliable supervision for whispering.

## Reproduce

Use fresh folders. The 16 blind votes are ordered by presentation.

```bash
. local/env.sh
p=local/inflection-replay
r=local/register-replay
w=local/cori-speech
mkdir -p "$p/new" "$r"
python -m experiments.neural.register_data "$r/data.json"
python -m experiments.neural.register_features "$r"
python -m experiments.neural.inflection_data "$p"
python -m experiments.neural.inflection_trials "$p"
python -m experiments.neural.inflection_render "$p" "$r"
python -m experiments.neural.inflection_score "$p"
python -m experiments.neural.inflection_ceiling "$p"
python -m experiments.neural.inflection_quiet "$p/quiet"
python -m experiments.neural.inflection_air "$p/air"
python -m experiments.neural.inflection_range "$p/range"
python -m experiments.neural.inflection_range "$p/hold" --hold
for m in "$w/inverted" "$p/fold-1/shape" "$p/fold-1/span"; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-inflection.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.neural.repeat_pairs "$p/blind-shape" --models "$p"/new/{inverted,shape}/attention --seed 765857735608553715
python -m experiments.neural.repeat_pairs "$p/blind-shape" --votes=-12-211221-1221-
python -m experiments.neural.repeat_pairs "$p/blind-span" --models "$p"/new/{inverted,span}/attention --seed 3323564420687337427
python -m experiments.neural.repeat_pairs "$p/blind-span" --votes=-21-12212--12-21
t='“Who told you the meeting was cancelled?”'
CUDA_VISIBLE_DEVICES='' ./cori.py attention "$t" --models "$p/fold-1/shape" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' ./cori.py attention --stream --models "$p/fold-1/shape" -o "$p/stream.wav"
```
