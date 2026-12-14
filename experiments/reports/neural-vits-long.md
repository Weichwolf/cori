# Seven-book VITS continuation

The listener preferred the [full-1042 reader](neural-vits-inventory-replication.md)
in three of four comparisons, particularly for avoiding metallic sound. Both
readers were rejected on the message sentence. The listener described a
smeared or doubled onset in “before”. This is a regression probe. A small
amplitude rebound before the release does not establish a waveform reset.

## Reproduction

Use the existing Piper environment and the original full-1042 checkpoint.
The parent contains generator and discriminator weights. Both optimizers
start fresh for this continuation. All later epoch checkpoints contain both
optimizers and both exponential schedules.

```sh
. local/env.sh
r=local/vits-long
python -m training.corpus.vits_data local/cori-speech "$r/data" --per-book 50000 --cap-by-availability --extended
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD" OMP_NUM_THREADS=2
python -u -m experiments.neural.vits_long "$r"
for n in 1 4 8 12
do
    python -m experiments.evaluation.vits_long "$r" "$n"
done
for stage in freeze secret-agent seacole
do
    python -m experiments.evaluation.vits_long_panel "$r" "$stage" 1 4 8 12
done
```

To resume, pass the last complete checkpoint to the training command with
`--resume` and set `--epochs` to the total desired epoch count. Filenames
count epochs from zero. Each batch advances the Lightning step twice.
The plan pins the parent, table, inventory, split, seed and model settings.
The inventory SHA-256 is
`1d4466d146a9d30c384a384ec16706e57df3ebdcabf48f8b2ad8e87a24c36113`.
Epoch shuffling uses seed 1801 plus the zero-based epoch. Reproduction
does not assume bitwise identical GPU training.

## Training design

Keep the 192-channel Piper VITS model with stochastic duration prediction.
Expand the previous six books with The Moving Picture Girls. Keep complete
sentences and punctuation-bounded clauses up to 16 seconds. The high
per-book ceiling admits all eligible units. None of the 17,356 WAVs
reached the signed 16-bit limits. Retain all twelve previous validation
chapters and reserve two more from the added book. Fit 15,587 units
(20.673 hours) and monitor eight utterances per reserved chapter (112
utterances, 0.167 hours). Earlier ancestors may have seen internal
validation material. Keep the separate evaluation books out of fitting.

Train in BF16 on an RTX 3060 with batches of eight, including the partial
last batch. Start the generator at 0.000050 and the discriminator at
0.000045. Multiply both rates by 0.95 after each epoch. Each epoch uses
1,949 batches of full reading units for alignment and latent prediction.
The adversarial waveform objective samples one 24,576-sample window per
unit at 22,050 Hz, about 4.83 hours per epoch. Windows may overlap.

## Listening protocol

Compare against the exact listener-selected ONNX at length scale 1.18,
zero duration and latent noise and 400 ms between sentences. Shuffle and
level-match each pair. Use new prose, dialogue and short diagnostic
sentences. Freeze both held book panels for every model before opening
either set of reference recordings. Alignment and acoustic errors are
diagnostics. They cannot establish perceived naturalness.

Epoch one shortened several pauses in the midnight scene. Epoch four
kept the scene moving but compressed “the blue coat I had given her”
and gave little indication of a change of speaker. A faint buzz followed
“quiet”. Neither early checkpoint clearly improved the timbre over the
parent.

## First twelve epochs

The first stage completed 23,388 batches in about 3 h 37 min with a
6,600 MiB peak CUDA allocation. The mean of the two validation Mel L1
checks per epoch moved from 0.4333 at epoch one to 0.4254 at eight and
0.4221 at twelve. Mean logged training values moved from 0.4372 to
0.4273 and 0.4245. The trajectory is noisy and does not show a widening
gap over this interval. Validation duration loss moved from 1.3543 to
1.3438. Epoch eight and twelve sounded more measured in the station
sentence. Neither solved the rushed middle of the longer scene.

Freeze the [nine Secret Agent excerpts](../protocols/secret-agent-vits-inventory-replication.json)
and [eight Seacole excerpts](../protocols/seacole-vits-text-prior.json).
The time ratio sums common aligned word durations relative to the
recording, excluding gaps. Spectral distance and absolute HNR error
are pooled medians in dB.

| Book | Reader | Time ratio | Spectrum | HNR error |
| --- | --- | ---: | ---: | ---: |
| Secret Agent (857 words) | full-1042 | 0.896 | 5.827 | 3.704 |
| | 1 | 0.889 | 5.809 | 3.673 |
| | 4 | 0.895 | 5.778 | 3.506 |
| | 8 | 0.902 | 5.733 | 3.358 |
| | 12 | 0.914 | 5.685 | 3.512 |
| Seacole (1,550 words) | full-1042 | 0.887 | 5.598 | 3.603 |
| | 1 | 0.897 | 5.548 | 3.523 |
| | 4 | 0.905 | 5.550 | 3.507 |
| | 8 | 0.920 | 5.497 | 3.299 |
| | 12 | 0.925 | 5.524 | 3.374 |

Mean passage-level absolute word duration error fell by 2.4 ms in
Secret Agent and 4.9 ms in Seacole at twelve. Both paired bootstrap
intervals exclude zero. Neither book establishes an improvement in
pitch motion. Listen to the largest spectral gains and losses per book,
including the highest-error word for epoch twelve. Level-match the
original, parent, eight and twelve. The recording breathes and stresses
“in her own house” and “I am not afraid” more convincingly. The models
leave a faint sound after “veil”. The Seacole address splits at titles,
including “Mrs.”, across checkpoints. The delivery after “Englishman did”
is flatter and quicker than the original. No change to the reader default.

## Longer continuation

Continue from the complete epoch twelve checkpoint with both optimizer
states and the existing exponential schedules. Keep the same training
and listening settings. Repeat the held comparison with epoch twelve as
a bridge. The support shared by all models can change between panels.

```sh
python -u -m experiments.neural.vits_long "$r" --epochs 36 --resume "$r/checkpoints/epoch-11-step-46776.ckpt"
for n in 18 24 30 36
do
    python -m experiments.evaluation.vits_long "$r" "$n"
done
for stage in freeze secret-agent seacole
do
    python -m experiments.evaluation.vits_long_panel "$r" "$stage" 12 18 24 30 36
done
```
