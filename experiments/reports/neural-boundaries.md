# Learning the length of unprinted pauses

Keep these checkpoints optional. I heard better grouping on several long
sentences. The extra pause in “any but a violent death” sounded wrong,
and all eight seeds together still picked that boundary. The additional
parser is only required when this experiment is selected.

## Training and validation

Reuse the intact inventory units and exclusions in [unprinted pauses](neural-breaks.md).
Keep at least two words on each side. Among 88,595 training boundaries,
1,636 had at least 120 ms of aligned silence. The four validation tracks
5, 110, 211 and 326 contributed 3,098 boundaries with 44 positives.
Parse each complete clause before producing boundary features. The
classifier sees 283 lexical and dependency features. Vector adds the two
adjacent spaCy contextual vectors (96 values each, scaled by 0.25).
No recorded pitch or timing enters playback.

Compare the original binary task with seven binary thresholds at
40, 80, 120, 180, 240, 320 and 500 ms. Ordered predicts eight disjoint bin
masses and sums them on each side of each cut. This guarantees monotone
probabilities. For independent predictions, interpolate the first downward
median crossing at or beyond 120 ms for a selected gap. Cap at 500 ms.
Select the strongest boundary per clause if its probability of at least
120 ms reaches .5. The first two rows below are detection controls only.

Use two hidden layers of 96 and 32 units, SiLU, dropout .2 after the first
layer and mean binary cross entropy. Average four models trained with
seeds 335–338, AdamW at .003 and 1,024 examples per batch. Twelve epochs
took about 1.0 s per fit on RTX 3060 or 1.6 s for Ordered, excluding parsing.
The five-model screen peaked below 360 MiB of allocated CUDA tensors.

| Features / outputs | Average precision at epochs 4 / 8 / 12 | Selected | Actual ≥120 ms | Actual zero | Gap MAE ms |
|---|---|---:|---:|---:|---:|
| Syntax 1 | .431 / .431 / .426 | 22 | 14 | 2 | — |
| Vector 1 | .418 / .419 / .447 | 21 | 12 | 6 | — |
| Syntax 7 | .423 / .436 / .441 | 18 | 13 | 1 | 6.089 |
| Vector 7 | .423 / .437 / .438 | 21 | 12 | 3 | 6.364 |
| Ordered | .420 / .415 / .411 | 19 | 11 | 5 | 6.513 |

Average precision uses all scores before the one-per-clause limit. The
remaining columns use epoch 12 with the limit. MAE measures requested
durations at all eligible boundaries, including skipped ones. Always
predicting zero gives 6.498 ms. Syntax 7 introduces four gaps where the
recorded gap was at most 35 ms, Vector 7 six and Ordered seven. A second
Vector 7 ensemble (339–342) reached .439 average precision, 10 positives
among 16 selections and 6.446 ms MAE. Both ensembles selected the same
four development boundaries. Their durations differed by up to 54 ms.

## Free reading and listening

Freeze the 32 chapter-six text-only WAVs, then jointly align them with the
originals. All 859 words matched. Median word error was 30 ms and mel
distance 5.44 dB for all three readers. Across 827 interword gaps the mean
absolute error was 16.92 ms for Context, 16.83 for Syntax 7 and 16.22 for
Vector 7. The paired passage bootstrap interval for the Vector change was
−1.96 to +0.44 ms. Median pitch error moved from 101.87 to 100.39 cents.
Only four readings gained pauses, so the evidence for generalization is weak.

| Passage and preceding word | Recording ms | Context ms | Syntax 7 ms | Vector 7 ms |
|---|---:|---:|---:|---:|
| 0006 oblivion | 360 | 0 | 300 | 310 |
| 0053 circle | 250 | 0 | 0 | 230 |
| 0055 usefulness | 510 | 0 | 0 | 270 |
| 0077 any | 0 | 0 | 230 | 220 |

In original-first level-matched triples I preferred Vector 7 in the first
three rows. “Circle” still sounded indistinct. The additional breath after
“any” broke up a connected expression. Both versions lacked the original
emphasis on “glory”. In 0080 the gap after “eyes” is still missing.

Among twelve contemporary prompts outside training, only map and light
triggered either model. Map was familiar from the earlier study. In
anonymous pairs I preferred the gap after “phone” and after “green” for
both models. The shorter Vector gap after “green” sounded particularly
fluid. These are single-listener impressions and pause presence is audible.
CPU playback of map was clear. I heard no click or repeated syllable.
A full rebuild reproduced all twelve Vector 7 modern PCM outputs exactly.
Future work should compare a parser-free model on more positive examples
and assess phrasing at the same time as duration.

## Reproduction

Install the isolated parser as described in [the earlier experiment](neural-breaks.md).
Start with Context and its frozen development renders. Use fresh folders.

```bash
w=local/cori-speech
r=local/boundary-final
export PYTHONPATH=local/syntax
python -m training.fit.reading_boundaries "$w" "$r"
python -m experiments.evaluation.modern_readings "$r/new-context" attention --models "$w/context" --prompts experiments/protocols/modern-boundaries.json
for name in syntax7 vector7; do
    python -m experiments.evaluation.reading_trials "$r/$name/attention.pt" "$w/test-$name"
    python -m experiments.evaluation.modern_readings "$r/new-$name" attention --models "$r/$name" --prompts experiments/protocols/modern-boundaries.json
done
python -m experiments.evaluation.listening_pairs "$r"/new-{context,syntax7}/attention "$r/syntax-pairs" --seed 9587545592981843107
python -m experiments.evaluation.listening_pairs "$r"/new-{context,vector7}/attention "$r/vector-pairs" --seed 3558365230288818828
python cori.py attention "When I finally looked up from the map on my phone the bus had already gone." --models "$r/vector7" -o "$r/map.wav"
unset PYTHONPATH
python -m experiments.evaluation.reading_alignment "$w/boundary-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{context,syntax7,vector7}
python -m experiments.neural.colour_playback "$r/book" "$w"/test-{context,vector7} --seed 15004585663687126800
```

For the second ensemble supply a fresh output directory and
`--seeds 339 340 341 342` to the training command.
