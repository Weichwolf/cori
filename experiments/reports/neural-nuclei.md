# Joint duration and pitch at stressed vowels

## Data

Freeze the [Sentence Mark](neural-punctuation.md) reader including its
word corrections, segment timing and pronunciation fixes. Generate the
inventory passages from text before reading the recorded phone clocks and
pitch. Use the same exclusions and validation tracks 5, 110, 211 and 326
as the [sentence context trials](neural-peaks.md). Keep whole sentence
sequences within contiguous inventory passages. Edge clauses can be
sentence fragments. Reconstruct the phone boundaries from the first
frame on each predicted phone clock.

Choose the unambiguous dictionary primary vowel of a multisyllabic word
or the only vowel of a content word. Apply this rule independently to
predicted and aligned phones. Match nuclei by word position. Compare
duration only where both have a nucleus. Compare the first and second
halves of voiced vowel frames separately, with at least two frames on
both sides of each comparison. Different pronunciations and alignment
errors can make the two vowels imperfect matches.

## Network and playback

Use the Joined context architecture with two attention blocks and width
128. Append the text-predicted vowel identity (16-dimensional embedding),
log vowel duration, fraction of word occupied and relative phone index
to the existing sentence BERT, lexical and predicted word timing inputs.
Keep unaccented words in context. Start with zero corrections. Three
bounded outputs adjust log duration by up to .3 and log pitch by up to
.1 per half. Adjust the vowel alone and round to 2–36 mel frames. Rerun
the existing word pitch correction with the new word lengths. Interpolate
the additional vowel pitch correction between quarter and three-quarter
positions, smoothing with a three-frame kernel. This leaves the durations
of neighboring consonants and pauses unchanged.

Clock learns timing only with smooth L1 in log duration (beta .1). Tone
learns pitch only with smooth L1 (beta .25 on five times log frequency)
and 1.6 times sentence pitch spread error. Both combines these objectives.
Plain removes the spread term and Range raises its weight to 3. Use the
[previous optimizer and batches](neural-sentence-pitch.md). Select epochs
0, 1, 2, 4, 8 or 12 by the mean across seeds of five times rounded
duration MAE in ms plus pitch MAE and .6 times spread error in cents.
The validation pitch diagnostic adds offsets to frozen half means.
The final audio also reflects changed durations and the acoustic network.

## Inventory validation

The frozen pass covered 6,824 training and 215 held passages with
4,264,693 frames. Fit 9,559 sentences with 68,891 matched nuclei and
validate on 311 with 2,319 matched nuclei. Each fit adds 426,179 parameters.
Use seeds 445–448 for each variant. On RTX 3060 the 20 completed fits
took 5–6 seconds each excluding preparation. Peak allocation during fits
reached 1,063 MiB with cached summaries. Interrupted preparation resumed
from local text-only inputs. Interrupted fits restarted with the same seeds.

| Model | Epoch | Rounded MAE ms | Pitch MAE cents | Spread error cents | Predicted spread cents | Durations changed |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 0 | 20.805 | 171.33 | 66.94 | 189.88 | 0% |
| Clock | 0 | 20.805 | 171.33 | 66.94 | 189.88 | 0% |
| Tone | 8 | 20.805 | 166.80 | 62.83 | 192.90 | 0% |
| Both | 8 | 20.772 | 166.67 | 63.05 | 192.16 | 1.9% |
| Plain | 0 | 20.805 | 171.33 | 66.94 | 189.88 | 0% |
| Range | 8 | 20.803 | 169.56 | 61.51 | 196.38 | 0.9% |

These are ensemble measurements. Epoch zero retained the parent.
Recorded spread averaged 227.38 cents. At epochs 1, 4, 8 and 12 mean
individual Both pitch MAE was 171.30, 170.13, 168.34 and 170.30 cents.
Rounded duration MAE was 20.81, 20.93, 20.84 and 20.90 ms. Plain reduced
pitch MAE to 167.34 at epoch eight but compressed pitch spread too far.
The joint model barely changes the existing segment timing.

## Free reading

Freeze each set of 32 text-only development WAVs before comparison. Joint
alignment matched 859 words throughout with 20 ms median absolute word
duration error. Independent chapters remain sealed. The following shortfall
uses the [whole-word peak metric](neural-peaks.md) on 37 sentences.

| Reader | Median mel dB | Pitch cents | Peak hits | Shortfall cents | Preferred / ties in 12 pairs |
|---|---:|---:|---:|---:|---:|
| Parent | 5.20 | 95.67 | 14 | 116.1 | — |
| Tone | 5.18 | 96.20 | 12 | 141.9 | 3 / 1 |
| Both | 5.19 | 94.89 | 13 | 137.8 | 6 / 0 |
| Range | 5.18 | 95.67 | 14 | 125.1 | 6 / 0 |

Both improved the pitch median on 14/32 passages. Mean paired pitch change
was −.25 cents with passage bootstrap 95% interval [−1.57, +1.24].
Mean mel change was −.023 dB [−.049, +.002]. Keep the existing CLI
network. The changes in the rendered readings are small and inconsistent.

I heard level-matched randomized pairs on twelve new texts. The prompts
were repeated across comparisons. Both helped the emphasis in “the
silence was worse” and “last minute”, but “every single socket” still
lacked force. In original-first triples for Both, the rise on “kite”
in 0091 and the breath after “eyes” in 0080 remain conspicuous differences.
In 0036 both synthetic versions rush “and, though” and miss the lift
on “fragile”. No clicks or loops stood out. I verified CPU playback and
listened to a two-sentence CPU stream with the joint model.

## Refund

I heard a verb-like vowel in “a refund” on the new refund prompt.
The stress dictionary permits both initial and final stress. The
normalized UK dictionary supplies only the reduced first vowel for
the singular. The training sequences contain no refund examples.
Use the initial long vowel in common determiner contexts with an
optional modifier from a short list. Keep explicit overrides.
This is a text heuristic and leaves other contexts unresolved.
On randomized pairs I preferred the new reading on late, full and bank.
The two verb WAVs were byte-identical. This change followed the model
comparison and affects its refund prompt. For the old reading, override
refund with the phones ɹ ɪ f ʌ n d in the checkpoint pronunciation map.
The pair seed was 13888417116338916171.

## Reproduction

Use the [lab setup](../../docs/control-lab.md), the selected Sentence Mark checkpoint
and fresh output paths. The joint and single-output models use the same
frozen text predictions. For the exact pre-correction listening prompts
use the refund override above.

```bash
w=local/cori-speech
python -u experiments/neural/nucleus_trials.py "$w/nucleus"
python -m experiments.evaluation.modern_readings local/nucleus-new/base attention --models "$w/punctS/selected" --prompts experiments/protocols/modern-nuclei.json --pitch-transfer
python -m experiments.evaluation.reading_trials "$w/punctS/selected/attention.pt" "$w/test-prospect"
for n in tone both range
do
  python -m experiments.evaluation.modern_readings "local/nucleus-new/$n" attention --models "$w/nucleus/$n" --prompts experiments/protocols/modern-nuclei.json --pitch-transfer
  python -m experiments.evaluation.reading_trials "$w/nucleus/$n/attention.pt" "$w/test-nuc$n"
done
python -m experiments.evaluation.reading_alignment "$w/nuc-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{prospect,nuctone,nucboth,nucrange}
python -m experiments.evaluation.paired_readings "$w/nuc-read" test-prospect
python -m experiments.neural.peak_scores "$w/nuc-read"
python -m experiments.neural.colour_playback local/nucleus-book-both "$w"/test-{prospect,nucboth} --seed 5463139851723386213
python -m experiments.evaluation.listening_pairs local/nucleus-new/{base,both}/attention local/prom-blind-nucboth --seed 4138718643372284488
python -m experiments.evaluation.listening_pairs local/nucleus-new/{base,tone}/attention local/prom-blind-nuctone --seed 12237522166239642276
python -m experiments.evaluation.listening_pairs local/nucleus-new/{base,range}/attention local/prom-blind-nucrange --seed 132134518050267579
python -m experiments.evaluation.modern_readings local/nuc-after neural --prompts experiments/protocols/modern-refund.json
```
