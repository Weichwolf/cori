# Confidence weighting for sentence pitch

Keep Inverted. Weighting both terms gave a small reduction in mean pitch
error. The synthetic speech still had less pitch variation than Cori, and
the listening test did not give a consistent preference.

## Training inventory

Repeat the [sentence experiment](neural-sentence-pitch.md) with Masked as
the base. Use its original inventory and clip splits. Freeze 6,824 training
and 215 validation predictions from text before collecting target pitch.
The current frontend produced 4,258,094 frames, 31 more than the earlier
experiment. Train a matched plain control in addition to comparing with
the existing reader. The 9,559 training sequences and 311 validation
sequences preserve punctuation and the original clip cuts.

Repeat Praat pitch extraction on the 5,846 training clips with sentence
units. Keep the original 85 Hz floor as the label. At each voiced speech
frame, give one vote each for the 70 and 110 Hz analyses if voiced and
within 100 cents. The ceiling is 420 Hz. Compare the same frame centres
on the full 16 kHz clips. Held tracks 5, 110, 211 and 326 supply no votes.

Of 2,588,105 voiced training frames, 2,417,709 received two votes,
101,115 one and 69,281 none. At least one alternative was unvoiced for
101,450 frames. At least one voiced alternative differed by over 600
cents for 19,001 frames. These categories can overlap. Agreement depends
on the analysis window, pitch range and voice quality. It cannot identify
the correct pitch by itself.

Average votes divided by two within each voiced half of a word. The
12,962 comparable halves with agreement below .75 had 331 cents MAE
from Masked against 148 cents on 168,886 unanimous halves. Among all
target halves with at least two frames, 94% of those below 120 Hz had
low agreement versus 3.7% at 160–240 Hz. The higher floor alone excludes
some low tones.

## GPU comparison

Keep the 422,786-parameter two-block Transformer, seeds 413–416,
optimizer and 1.6 spread coefficient. Run 12 epochs per seed. Each fit
took 4.32–8.15 seconds on the RTX 3060, up to 699 MiB of allocated
tensors. Some fits overlapped. Feature preparation is additional.
Set training mass to 0.1 + 0.9 times squared agreement. Point uses this
only for smooth L1. Both also uses the weighted means and variances
in the sentence spread loss. Balanced additionally rescales weights to
mean one within each 40 Hz band of eligible training targets. Validation
retains the unweighted loss diagnostics throughout.

| Mode | Mean seed MAE at epochs 0 / 1 / 2 / 4 / 8 / 12 | Epoch | Ensemble MAE | Spread error | Spread |
|---|---|---:|---:|---:|---:|
| Existing | — | 4 | 163.32 | 63.26 | 211.35 |
| Plain | 164.96 / 163.87 / 164.65 / 164.23 / 164.69 / 165.05 | 2 | 163.64 | 62.78 | 212.70 |
| Point | 164.96 / 163.63 / 165.31 / 165.43 / 164.46 / 166.59 | 2 | 164.25 | 62.32 | 214.32 |
| Both | 164.96 / 162.85 / 163.40 / 163.73 / 163.30 / 164.22 | 4 | 162.88 | 64.41 | 210.00 |
| Balanced | 164.96 / 162.94 / 164.29 / 164.07 / 164.17 / 165.68 | 2 | 163.20 | 63.43 | 211.52 |

All values in cents. The epoch criterion is mean seed MAE plus 0.6
times spread error. Original mean sentence standard deviation was 251.22.

## Frozen audio

Replace only the sentence pitch weights in Inverted. Freeze all 320
readings on the first 64 [cadence passages](neural-cadence.md) before
scoring against recordings. Check identical phone clocks. Re-extract
pitch on the WAVs on both sides using three floor settings. Average
absolute errors over all comparable voiced word halves within each
passage, then average passages equally. At 85 Hz there are 3,507 common
halves. This repeated development panel has no locked excerpts.

| Reader | MAE at 70 / 85 / 110 Hz | Mean passage spread at 85 Hz | Spread error |
|---|---|---:|---:|
| Inverted | 161.21 / 161.63 / 151.75 | 215.62 | 65.24 |
| Plain | 162.28 / 161.13 / 152.28 | 215.61 | 63.94 |
| Point | 162.60 / 162.10 / 152.93 | 218.07 | 63.98 |
| Both | 160.74 / 160.68 / 150.73 | 213.84 | 66.52 |
| Balanced | 161.85 / 161.24 / 151.98 | 214.82 | 65.47 |

Original mean spread was 271.47 cents. Both improved 39 of 64 passages
against Inverted at 85 Hz. The paired 95% interval over 10,000 passage
resamples was −2.37 to +0.50 cents, and −2.10 to +1.16 against Plain.
The interval against Inverted at 110 Hz was −1.84 to −0.22 cents.
These are exploratory comparisons across multiple settings.

I listened to matched originals, Inverted and Both on the largest
gain and loss. On 05-0077-11 the emphasis of “interest and sympathy”
came closer but the original still flowed more freely between phrases.
On 326-0001-897 both synthetic readings were distinctly slower and more
deliberate on “some one coming in search of us”. Breaths were audible,
with the original softer and less regular. In anonymous level-matched
fresh pairs I preferred Both four times and Inverted four times, with
four ties. Balanced won six against three with three ties. The second
panel repeated the same text, and the differences were subtle. No loops
or clicks stood out. The pause before “Why?” felt long. Both ran on CPU.

I also heard “April” losing its R. The higher-weight UK entry omits it.
Use the explicit five-phone variant for this exact faulty entry. I heard
the corrected month in a standalone CPU reading and twice in a stream.

## Reproduction

Use [the lab setup](../../docs/control-lab.md) through Inverted. The experiment
ran at 9da1031 before the April correction, which affects two training
clips and one fresh prompt. Use fresh output directories.

```bash
w=local/cori-speech
p=local/reliable
mkdir "$p"
python -m experiments.neural.reliable_data "$p/data.pt"
python -m experiments.neural.pitch_reliability "$p/labels.pt"
python -m experiments.neural.reliable_trials "$p" plain point both balanced
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p"/{plain,point,both,balanced}
python -m experiments.neural.reliable_score "$p/valid" inverted plain point both balanced
for m in "$w/inverted" "$p"/{point,both,balanced}; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-reliable.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,balanced}/attention "$p/ab-balanced" --seed 14410685972055769698
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,both}/attention "$p/ab-both" --seed 2279991087637095527
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'If the last train leaves at ten, how are we going to get home?' --models "$p/both" -o "$p/cpu.wav"
```
