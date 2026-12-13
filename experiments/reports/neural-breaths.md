# Multiple pauses inside a clause

Select Blend with six-word spacing on top of [Expressive](neural-sentence-pitch.md).
The task is to learn where Cori stops within unpunctuated text. An aligned
gap is evidence for a pause but cannot by itself identify an inhalation.
The existing [breath decoder](neural-air.md) remains responsible for the
waveform. All decisions in playback use text only.

## Training

Reuse [Joint 8](neural-semantics.md) lexical and BERT inputs, and aligned
gap and adjacent pitch targets. Training has 88,595 boundaries in 15,799
intact clauses. Leave at least two words on each side. Of the training
clauses, 1,266 have one internal gap of at least 120 ms, 161 have two and
16 have three. The old decoder could only choose one. Validation on
tracks 5, 110, 211 and 326 has 3,098 candidates in 541 clauses with 44
positives. Six clauses have two. Twenty positives occur in clauses of
at least 20 words. Keep the independent evaluation chapters sealed.

Project 1,702 features to 96 channels with SiLU and dropout .25. Single
goes directly to the 32-channel output head. Near adds two residual
three-tap convolutions with dilations 1 and 2. Joint also learns to
predict the presence of another substantial gap within four words to
either side. Wide uses 192 channels, adds dilation 4 and has 665,867
parameters per seed. Mask padding between convolutions and in the loss.

Minimize binary cross entropy averaged over seven duration thresholds
plus .05 times absolute error on adjacent voiced log pitches scaled by
five. Add .25 times binary cross entropy on the two neighboring pause
labels for Joint and Wide. Train with AdamW at .002 and clip gradient
norm to one. Shuffle groups of clauses bucketed by length in batches
of up to 256. Screen seeds 417–418, then repeat Joint and Wide on seeds
419–422. All runs used 12 epochs. The RTX 3060 took 1.64–3.57 seconds
per fit and peaked at 815 MiB allocated, excluding data preparation.

## Validation

Average the seed probabilities. Take the strongest remaining position
with probability at least .5 of a pause reaching 120 ms, suppress nearby
peaks and repeat. Use the existing interpolation of median gap length.
Pilot spacing was five words. The table reports average precision at
epochs 2, 4, 8 and 12. Other columns use epoch 4, which was competitive
across architectures before longer training degraded ranking. False
insertions count references of 35 ms or less, so a 70 ms reference
counts as neither a hit nor a false insertion here.

| Model | AP | Selected | Hits | False insertions | Long clause hits | Gap MAE ms |
|---|---|---:|---:|---:|---:|---:|
| Joint 8, one pause | .533 | 31 | 18 | 9 | 6 | 6.043 |
| Joint 8, multiple | .533 | 36 | 20 | 12 | 8 | 6.149 |
| Single | .474 / .519 / .507 / .525 | 14 | 10 | 2 | 6 | 6.074 |
| Near | .493 / .549 / .508 / .532 | 28 | 18 | 6 | 9 | 5.845 |
| Joint | .506 / .541 / .497 / .466 | 32 | 20 | 6 | 9 | 5.897 |
| Wide | .535 / .516 / .471 / .500 | 28 | 18 | 6 | 9 | 5.708 |
| Joint repeat | .490 / .503 / .503 / .471 | 34 | 20 | 8 | 9 | 5.927 |
| Wide repeat | .492 / .547 / .537 / .532 | 32 | 21 | 6 | 10 | 5.532 |
| Blend | .567 | 33 | 20 | 8 | 8 | 5.736 |

Blend averages Joint 8 and Wide repeat at epoch four with equal weights.
It preserves more of the baseline's useful pauses on free readings.
Three or four words of spacing scored 5.648 ms but allow close clusters.
Five and six produced identical validation counts and MAE. Seven
reduced hits to 19 and increased MAE to 5.827 ms. These are small
counts and the sweep is exploratory.

## Listening and selection

Sixteen fresh long texts in modern-breaths exercise the models. I heard
randomized level-matched pairs for the four changes of pause location
with Wide repeat (seed 3134162437448246063). I preferred the additional
grouping in train, garden and winter. The break after river in road
felt unnecessary. With Blend I preferred the added pause after house
in garden, but three breaks in winter sounded choppy (seed
17690973812602849321). I had already inspected the predicted positions,
so hearing a new break could reveal the model. Increasing spacing to
six removed the break after short and retained those after months and
snow. This was the only changed placement among the 16 prompts. The
revised CPU reading sounded more connected. This is development evidence
from one listener.

Freeze all 32 chapter-six WAVs for each reader before alignment. All
859 words matched. Median and P90 absolute word duration errors stayed
at 20 and 80 ms. Gap MAE covers all 827 word boundaries.

| Reader | Mel median / P90 dB | Pitch cents | Word pitch correlation | Voiced coverage | Gap MAE ms |
|---|---|---:|---:|---:|---:|
| Expressive | 5.20 / 7.50 | 97.56 | .7654 | .8893 | 15.31 |
| Wide repeat | 5.18 / 7.61 | 97.84 | .7697 | .8870 | 15.51 |
| Blend | 5.18 / 7.50 | 96.20 | .7719 | .8881 | 15.11 |

For Blend the paired mean change in passage medians was −.002 dB
[−.016, .013] and −.962 cents [−2.704, .096]. Gap MAE change was
−.19 ms [−.85, .38]. All bootstrap intervals include zero. Both
Expressive and Blend have five new aligned gaps exceeding 35 ms.

In original-first triples I preferred Wide after oblivion in 0006 and
before until in 0094 (seed 372509008788158281). Wide still missed the
first pause after lectures, before upon. For Blend I preferred the
added breath in 0006 and the delivery in 0055, but favored Expressive
in 0009 (seed 15783678958906533880). Blend recovers only 180 ms of a
360 ms gap after oblivion. The voice remains thin in places and still
runs through both occurrences of lectures.

## Verb pronunciations

The winter text exposed a long /iː/ in relied. Auditing similar
dictionary inconsistencies found seven repairs. Borrow the stem from
the past tense for apply, supply, multiply and intensify. Use the
corresponding forms of spy and deny for spied and denying. Avoid a
blanket spelling rule since overly and overlying are different words.
In modern-verbs I preferred all seven changed forms to the original
(seed 11588036395396730535). Reply was already corrected by the CLI
and byte-identical. The first repair for relied used rely. I then
used relies to keep the initial /ɪ/ of the original relied and heard
the resulting /ɹ ɪ l aj d/ in the complete winter sentence. All 32
final chapter renders matched Blend byte for byte after the pronunciation
and spacing changes.

Streaming the 16 new long sentences produced 108.62 seconds of speech.
Cold first output took 4.28 seconds. Warm median first block latency
was 99.46 ms with a real-time factor of .0605. Peak block difference
against whole-sentence decoding was below .16 PCM units.

## Reproduce

Follow the [lab setup](../../docs/control-lab.md) through Expressive, preserving
its test-arcexpressive render. Each command requires fresh output
directories. The two training runs originally shared the same cached
features. The CLI below recomputes them from the inventory.

```bash
w=local/cori-speech
python -m training.fit.breath_trials "$w/breaths"
python -m training.fit.breath_trials "$w/breathsB" --modes joint wide --seeds 419 420 421 422
for n in arcs2/expressive breathsB/wide4 breathsB/blend breathsB/diction; do
  python -m experiments.evaluation.modern_readings local/breath-new/${n##*/} attention --models "$w/$n" \
    --prompts experiments/protocols/modern-breaths.json
done
for n in blend diction; do
  python -m experiments.evaluation.modern_readings local/breath-verbs/$n attention --models "$w/breathsB/$n" \
    --prompts experiments/protocols/modern-verbs.json
done
python -m experiments.evaluation.listening_pairs local/breath-new/{expressive,blend}/attention \
  local/prom-blind-breathblend --seed 17690973812602849321
python -m experiments.evaluation.reading_trials "$w/breathsB/wide4/attention.pt" "$w/test-breathwide"
python -m experiments.evaluation.reading_trials "$w/breathsB/blend/attention.pt" "$w/test-breathblend"
python -m experiments.evaluation.reading_alignment "$w/breath-read" "$MFA_ROOT_DIR/pretrained_models" \
  "$w"/test-{arcexpressive,breathwide,breathblend}
python -m experiments.evaluation.paired_readings "$w/breath-read" test-arcexpressive
python -m experiments.neural.colour_playback local/blend-book "$w"/test-{arcexpressive,breathblend} \
  --seed 15783678958906533880
cp "$w/breathsB/diction/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/breath-selected --prompts experiments/protocols/modern-breaths.json
```
