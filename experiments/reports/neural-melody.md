# Separate pitch prediction for Cori

The selected model, Duet, runs two frozen [phrase encoders](neural-phrase.md)
on the same expanded text as [Air with glides](neural-inhale.md). It averages
their predicted log frequencies before pitch conditioning. The main model
retains control of durations, voice probability, energy and the mel decoder.
The same pronunciation table and pause networks are used throughout. Audio
can still change around a pause because the decoder sees the new pitch.

The acoustic model has 2,298,644 parameters and the two extra encoders
contain 1,863,300 each, including their unused duration heads. The local
checkpoint grew from 9.7 to 24 MiB. See the [lab setup](../../docs/control-lab.md)
for a full rebuild. No original audio or timing is needed in playback.

## Pitch transfer

All conditions start with the same word and phone clocks. Use the two
earlier training seeds separately, their mean, or the mean expanded by
20% about the predicted voicing-weighted centre. Fit no new weights here.
Validation MAE uses 140,791 frames of 687 inventory validation units with
aligned durations. All other columns use 32 text-only chapter-six readings,
jointly aligned after rendering. All 859 words matched and median word
duration error remained 30 ms. No locked excerpts were opened.

| Pitch source | Validation pitch MAE cents | Median pitch error cents | Median mel dB | Pitch span cents | Word pitch correlation |
|---|---:|---:|---:|---:|---:|
| Air with glides | 157.67 | 108.24 | 5.59 | 568 | .715 |
| Phrase 322 | 153.10 | 104.96 | 5.45 | 585 | .729 |
| Phrase 323 | 152.29 | 106.24 | 5.47 | 614 | .725 |
| Duet | 151.01 | 101.87 | 5.44 | 604 | .729 |
| Expanded Duet | 156.37 | 108.24 | 5.44 | 724 | .735 |

The original span is 743 cents. Expansion restored most of it but increased
pitch error. Duet's aligned validation mel MAE went from .6801 to .6846,
a small regression despite the gains on synthesized readings. It improved
the passage median mel distance on 28 of 32 passages and pitch on 21.
Mean paired changes were −.167 dB and −8.44 cents. Resampling 32 passages
10,000 times gave descriptive 95% intervals of [−.216, −.118] dB and
[−15.85, −1.81] cents. These are changes in the average of passage medians,
distinct from the pooled medians above. This repeatedly used development
chapter cannot establish generalization to other books.

## Decoder adaptation

Freeze both pitch encoders and all layers before the conditioning projection.
Train that projection, the back convolutions and mel output using predicted
prosody throughout. Compare the same adaptation on the original voice.
Use AdamW, seed 324, 1,500 steps, initial learning rate .00015 and cosine
decay to .00002. Select on sampled validation mel L1 plus .35 times
first-difference L1. Both optima were at step 1,000.

| Run | Sampled mel L1 at 0 / 500 / 1000 / 1500 | CUDA seconds | Peak MiB |
|---|---|---:|---:|
| Air with glides | .6772 / .6754 / .6754 / .6766 | 15.1 | 1491 |
| Duet | .6800 / .6738 / .6737 / .6751 | 27.0 | 1506 |

In a separate joint alignment, Duet changed from 5.44 dB and 102.17 cents
to 5.53 dB and 106.24 cents after adaptation. The original model changed
from 5.61 dB and 108.92 cents to 5.55 dB and 110.31 cents. Keep Duet
without adaptation. The improved sampled loss did not carry over to playback.

## Listening and playback

On anonymous level-matched pairs, I preferred Duet four times on the ten
modern prompts, the original five times, with one tie. Expanded Duet tied
five to five. On eight additional prompts I preferred Duet six times and
adapted Duet five times against the original. These are single listening
passes. The ticket, alert and window readings sounded more expressive.
The contrast between “green” and “grey” and the surprise in “everyone?”
remain weak. In matched original comparisons, 0010 had a similar cadence
but softer articulation. In 0102, the worst pitch case at 207 cents, the
opening and the break after “nurses” still differ audibly from Cori.

The GPU CLI matched the saved window WAV byte for byte. CPU and streaming
playback also sounded clean. Ten modern prompts produced 51.2 s of streamed
audio in 6.27 s with startup. First PCM arrived after 2.84 s cold, with
39.8 ms median warm first block after each sentence was available.

## Reproduction

Start with the lab setup and prior development renders under test-air-glides.
Use Bash and fresh output directories.

```bash
w=local/cori-speech
for seed in 322 323; do
    python -m training.fit.reading_melody "$w/tune$seed" "$w/air-glides/attention.pt" "$w/phrase$seed/attention.pt"
done
python -m training.fit.reading_melody "$w/range" "$w/air-glides/attention.pt" "$w"/phrase{322,323}/attention.pt --gain 1.2
python -m experiments.evaluation.reading_validation "$w" "$w"/{air-glides,tune322,tune323,duet,range}/attention.pt
python -m experiments.neural.adapt_melody "$w" "$w"/{duet,air-glides}
for name in duet range tune322 tune323 adapt-{duet,air-glides}-324; do
    python -m experiments.evaluation.reading_trials "$w/$name/attention.pt" "$w/test-$name"
done
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/melody-first" "$models" "$w"/test-{air-glides,duet,range,tune322,tune323}
python -m experiments.evaluation.paired_readings "$w/melody-first" test-air-glides
python -m experiments.evaluation.reading_alignment "$w/melody-adapt" "$models" "$w"/test-{air-glides,duet,adapt-duet-324,adapt-air-glides-324}
for name in air-glides duet range adapt-duet-324; do
    for set in english prosody; do
        python -m experiments.evaluation.modern_readings "$w/$set-$name" attention --models "$w/$name" --prompts "experiments/protocols/modern-$set.json"
    done
done
python -m experiments.evaluation.listening_pairs "$w"/english-{air-glides,duet}/attention "$w/duet-pairs" --seed 8197100891041334215
python -m experiments.evaluation.listening_pairs "$w"/english-{air-glides,range}/attention "$w/range-pairs" --seed 7971831097896640412
python -m experiments.evaluation.listening_pairs "$w"/prosody-{air-glides,duet}/attention "$w/extra-pairs" --seed 10368600732789924104
python -m experiments.evaluation.listening_pairs "$w"/prosody-{air-glides,adapt-duet-324}/attention "$w/adapt-pairs" --seed 11397433618424147233
```
