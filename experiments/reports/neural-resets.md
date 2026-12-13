# Pitch across clause boundaries

Keep the [Context](neural-context.md) checkpoint. The existing two pitch
encoders were trained on separate clauses but benefit from seeing the
whole passage at inference. Further joint training reduced the pitch
range in all four runs. No locked material was used.

## Two experiments

1. Keep predicted phone lengths and waveform decoding continuous. Pack
   the frames of each clause separately for both pitch encoders, keeping
   the following gap and including leading silence only in the first unit.
   Mix these contours with the ordinary full reading in log frequency.
2. Keep full context at inference. Join contiguous units in each inventory
   recording up to sentence punctuation, respecting skipped ranges and clip
   edges. This yields 9,559 training and 311 validation sequences, including
   sentence fragments. The same four tracks are held out. Jointly minimize
   voiced-frame absolute log pitch error of the two-encoder average on
   aligned clocks. Train either the slow branches and prosody heads (Phrase)
   or the full pitch encoders (Full). Frozen layers in those encoders still
   use training dropout. Leave duration, gap, breath and spectral models fixed.

Use AdamW at 0.00008 decaying to 0.00001 by cosine over 800 updates,
gradient norm limit one, 4,096-frame target batches and BF16 autocast.
Select by FP32 pitch MAE over all joined validation sequences at steps
0, 50 and every 200. Timings include validation and exclude data preparation.

| Run | Validation cents at 0 / 200 / 400 / 800 | Best step | RTX 3060 seconds | Peak MiB |
|---|---|---:|---:|---:|
| Phrase 333 | 150.95 / 150.77 / 150.45 / 150.03 | 800 | 14.8 | 1653 |
| Phrase 334 | 150.95 / 152.27 / 150.89 / 150.07 | 800 | 15.1 | 1653 |
| Full 333 | 150.95 / 152.34 / 150.18 / 150.63 | 400 | 22.9 | 1678 |
| Full 334 | 150.95 / 152.06 / 151.09 / 150.58 | 800 | 23.2 | 1678 |

## Text-only playback

Render all 32 chapter-six scripts before joint alignment in each comparison.
All 859 words matched and median duration error remained 30 ms. For each
printed boundary take median voiced F0 in up to 300 ms of the preceding
clause end and the following clause start, using each recording's own
word times. Require four voiced samples per side at 10 ms spacing in all
variants. Subtract in cents. This retained 76 of 79 boundaries, including
69 with a reference gap of at least 150 ms. The reference median rise was
622 cents. The mean absolute error measures each paired change separately.

| Reader | Median rise cents | Rise MAE cents | Pitch span cents | Median pitch error cents | Median mel dB |
|---|---:|---:|---:|---:|---:|
| Context | 612 | 155 | 604 | 101.87 | 5.44 |
| Half local | 549 | 164 | 583 | 108.24 | 5.45 |
| Fully local | 507 | 187 | 569 | 112.95 | 5.47 |
| Phrase 333 | 516 | 174 | 546 | 108.92 | 5.48 |
| Phrase 334 | 510 | 175 | 547 | 108.92 | 5.47 |
| Full 333 | 505 | 172 | 543 | 107.56 | 5.47 |
| Full 334 | 505 | 171 | 540 | 106.24 | 5.44 |

For longer gaps, rise MAE was 160 cents for Context and 180–185 for
the adapted readers. Phrase 333 improved pitch on 11/32 passages, with
a mean change of +7.61 cents across passage medians (95% paired bootstrap
interval +2.24 to +13.34). Small gains in aligned validation error can
hide a flatter delivery. Test the distribution of pitch changes during
model selection before spending more time on this loss.

## Listening

On eight new active-level matched anonymous pairs I weakly preferred
Phrase 333 five times and Context twice, with one tie on keys. Both
pronounced “inside” like “insaid” and “cafe” like “caffy”. No obvious
clicks or repetitions. In original-first anonymous triples I slightly
preferred Phrase 333 on 0077 (largest pitch improvement) and 0053 (largest
regression). Both missed Cori's emphasis on “glory” and rushed “circle I”.
The script contains no comma after “circle”. Context was more expressive
on 0102. Both shortened the break after “nurses” and lost pitch too soon
on “his disposition was gentle”. The first “his” was already close to
the reference. Listening preferences are from one pass by one listener.

After the comparison, corrected three specific UK dictionary sequences
in the clause reader. Normalization folds café to cafe. Both spellings,
the plural and ballet now use the final /eɪ/ diphthong. CPU and CUDA
playback of “We passed two cafés on our way to the ballet” sounded clear
and similar, though PCM was not identical. The modern cafe prompt will
therefore differ on rerun. No chapter-six script used these words.

## Rebuild

Use the [lab setup](../../docs/control-lab.md) and Bash with fresh output directories.
Reuse the frozen Context renders if already available.

```bash
w=local/cori-speech
r="$w/joined-pitch"
python -m experiments.neural.phrase_tuning "$r"
python -m experiments.evaluation.reading_trials "$w/context/attention.pt" "$w/test-context"
for name in partial reset phrase333 phrase334 full333 full334; do
    python -m experiments.evaluation.reading_trials "$r/$name/attention.pt" "$w/test-$name"
done
models="$MFA_ROOT_DIR/pretrained_models"
python -m experiments.evaluation.reading_alignment "$w/reset-read" "$models" "$w"/test-{context,reset,partial}
python -m experiments.evaluation.reading_alignment "$w/joined-read" "$models" "$w"/test-{context,phrase333,full333,phrase334,full334}
for folder in "$w"/{reset-read,joined-read}; do
    python -m training.fit.phrase_resets "$folder"
    python -m experiments.evaluation.paired_readings "$folder" test-context
done
python -m experiments.neural.colour_playback "$r/book" "$w"/test-{context,phrase333} --seed 8271881452541056902
for model in "$w/context" "$r/phrase333"; do
    python -m experiments.evaluation.modern_readings "$r/new-${model##*/}" attention --models "$model" --prompts experiments/protocols/modern-reset.json
done
python -m experiments.evaluation.listening_pairs "$r"/new-{context,phrase333}/attention "$r/blind" --seed 17215060507626233017
```
