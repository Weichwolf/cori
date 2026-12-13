# Reporting voice levels

The selected neural checkpoint lowers the voice on reporting clauses such
as “she asked” after direct speech. It retains the earlier pitch and pause
models. This is a conditional level adjustment. It cannot generate whisper
phonation, change the rhythm or fix a misplaced accent.

## Training

Use the [repaired inventory](neural-transitions.md). Freeze Attribution
waveforms and word clocks from text for 786 mixed training passages. For each
non-silence word compute 10 log10 mean square amplitude, separately on the
predicted and aligned clocks. Subtract the average dB of the last two words
inside the quote (one for a single word). Predict the remaining reference
minus synthetic difference for up to six words of the next clause. This
cancels the recording level and file normalization. There are 746 exits,
177 with a recognized reporting clause. In those clauses the first two
words need mean corrections of −5.21 and −5.75 dB respectively.

The MLP sees punctuation, reporting and pronoun flags, presence of “said”
and span length. Use SiLU, six bounded outputs, masked smooth L1 loss
(beta 2 dB), full batches and AdamW at 0.015. Reserve clips with the first
SHA256 byte of the clip ID below 51 for inner validation (159 exits, 44 tags).
Repeat with all training clips. Seeds 471–474, 24 fits including refits.
The RTX 3060 used under 18 MiB allocated for this stage. The three groups
of eight fits took 1.55, 0.75 and 0.74 seconds after feature preparation.
The waveform pass takes minutes and dominates runtime.

Mean inner validation absolute word error in dB on the 44 reporting clauses
after clamping positive gains to zero, averaged across seeds.

| Training scope | Hidden width | Initial | 10 | 25 | 50 | 100 epochs |
|---|---:|---:|---:|---:|---:|---:|
| Reporting only | 4 | 5.89 | 3.52 | 2.90 | 2.92 | 2.95 |
| All exits | 4 | 5.89 | 3.55 | 2.87 | 2.83 | 2.82 |
| All exits | 32 | 5.89 | 2.91 | 2.83 | 2.83 | 2.97 |

Select the width-four all-exit ensemble at epoch 100. Average four predictions
(66 parameters each), restrict to −7 through 0 dB and smooth the dB steps
over 50 ms before multiplying the decoded waveform. Use the same sample
clock across streamed blocks. A rerun from frozen readings reproduced the
selected checkpoint byte for byte.

## Validation and listening

Freeze all 30 validation readings before scoring. Compare the level change
between up to two adjacent words on each side. The 12 reporting clauses
come from just nine passages. Cori dropped 4.30 dB on average and Attribution
dropped 0.23 dB. Errors below are absolute dB on the **rendered waveforms**.

| Inference | Into quotes (26) | Reporting (12) | Other exits (17) |
|---|---:|---:|---:|
| Attribution | 2.96 | 4.07 | 3.72 |
| Reporting training only | 2.48 | 2.45 | 3.72 |
| Small, all exits | 2.37 | 2.55 | 2.65 |
| Wide, all exits | 2.35 | 2.23 | 2.71 |
| Selected Small, reporting only | 2.50 | 2.55 | 3.72 |

Small improved six of nine passages on reporting clauses. The 95% paired
bootstrap interval for change was −3.94 to +1.24 dB (10,000 passage draws,
seed 463). The small, reused validation set leaves substantial uncertainty.
Wide had better reporting error here but worse inner generalization.

On level-matched anonymous pairs I preferred Small on 9/12 new reporting
sentences and 5/6 more in a second panel. For other returns to narration
it split 3/6. Accordingly restrict deployment to recognized reporting clauses.
The selected default reproduced all 18 Small reporting WAVs and all six
Attribution ordinary narration WAVs byte for byte. One listener, audible
gain differences and selection after listening limit the inference.

In direct matched comparisons with Cori, “he said” in 326-0005-6 sat better
under the quote, but the long hush before “They raised him up” was missing.
The repetition in 211-0032-11 still ran fast. The worst regression was
211-0028-5. Cori whispers “Who's there?” then speaks more normally. The
synthetic reading lowers the reporting voice even here. At the return to
speech the absolute contrast error rose from 6.28 to 12.49 dB. The voice
retains its general identity but lacks the breathy quality and urgency of
the original. No obvious clicks or loops in the excerpts heard.

Standalone CPU playback of “Where did you leave the phone?” was clear.
The first panel streamed 45.17 s of audio in 8.81 s including startup.
Cold first output took 4.69 s, warm median first block 85 ms, warm real-time
factor 0.081, peak block discrepancy 3.89 PCM counts against full decoding.
I heard a smooth reporting transition in the first streamed sentences.

## Reproduction

Follow [the lab build](../../docs/control-lab.md) through the selected checkpoint.
Use fresh output paths and the local inventory. To replay both panels run

```bash
w=local/cori-speech
python -m experiments.neural.transition_playback local/relative-check "$w"/{attribution,relative/tag,relative/small,relative/wide,relative/selected} --inventory "$w/dash-joins"
python -m experiments.neural.relative_levels local/relative-check/attribution --held --compare local/relative-check/{tag,small,wide,selected}
for suffix in '' -extra; do
  for model in attribution relative/small; do
    python -m experiments.evaluation.modern_readings "local/panel$suffix/${model##*/}" attention --models "$w/$model" --corpus "$w/dash-joins/four-books/clips.json" --prompts "experiments/protocols/modern-relative$suffix.json"
  done
done
python -m experiments.evaluation.listening_pairs local/panel/{attribution,small}/attention local/pairs-relative --seed 5189464079970810687
python -m experiments.evaluation.listening_pairs local/panel-extra/{attribution,small}/attention local/pairs-relative-extra --seed 3207928616750510152
python -m experiments.evaluation.stream_trials local/relative-stream --prompts experiments/protocols/modern-relative.json
CUDA_VISIBLE_DEVICES='' ./cori.py neural '“Where did you leave the phone?” she asked, looking around the room.' -o local/relative-cpu.wav
```
