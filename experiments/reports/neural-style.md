# Sentence style from dialogue

Retain [Inverted](neural-reactions.md) and repair eight dictionary entries.
The most useful result for future modeling was the gap between the ability
to render a known style and the ability to infer it from text.

## Fit and reconstruction

Freeze Inverted frames and WAVs for 786 mixed quotation training passages
from the corrected inventory. Partition each sentence at quote transitions.
Compute recorded minus synthetic offsets for the first and second half of
shared voiced word halves (at least two frames per clock per half), log
total speaking duration excluding gaps, median vowel spectral balance and
median vowel periodicity. Spectral balance is the power ratio of 2–6 kHz
to 100–1000 Hz on 40 ms Hann windows. Use the [autocorrelation estimate](neural-phonation.md)
on the same windows. Require four vowel frames per clock and two shared
voiced halves. Periodicity is an auxiliary target. These features cannot
represent all changes in phonation.

Normalize by 150 cents, 150 cents, 0.12 log duration, 3 dB and 0.04.
Reserve clips with first SHA256 byte below 51 for inner scoring (560
regions, 2,121 remaining). The parent already knows these chapters.
Compare 14 structural cues including quotation state, punctuation,
position, length and attribution type with the same cues plus mean
frozen BERT embeddings. Use one hidden SiLU layer and 20% dropout.
The text network either predicts offsets directly or predicts a code
shared with an autoencoder trained on the five acoustic targets.

Minimize smooth L1 with beta 0.4 on predictions plus 0.5 on reconstructions
and 0.1 on code agreement with detached acoustic codes for latent models.
Clip fitting targets to three normalized units and corrections to one.
AdamW 0.008, gradient norm limit one, full batches, seeds 531–534.
Select on the mean normalized absolute error of the four rendered
features and average four refits on the full training subset. RTX 3060,
24 screening fits and 24 refits. Four screening fits took 0.81–1.73
seconds with 26–41 MiB allocated after feature preparation.

| Text input | Width | Code size | Step | Inner score |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | | | 0 | .9115 |
| Structural | 32 | Direct | 200 | .8224 |
| Structural | 32 | 2 | 100 | .8343 |
| Structural | 32 | 4 | 200 | .8264 |
| With BERT | 32 | Direct | 40 | .8338 |
| With BERT | 32 | 2 | 15 | .8381 |
| With BERT | 96 | 4 | 15 | .8381 |

At steps 0/5/15/40/100/200 the structural direct model scored
.9115/.8704/.8374/.8342/.8254/.8224. Direct BERT reached .8994
at 200. Increasing capacity did not help here.

**Training-only reconstruction.** Decode the acoustic four-dimensional
structural code on 64 training passages ordered by SHA256 of passage key.
Resample the cached pitch correction per phone after duration changes.
The text-only arms recompute their pitch corrections. Interpolate the
two pitch offsets across the region, round durations per word and ramp
the log-mel gain across bands 26–44. Measure the resulting PCM again.
Across 224 regions the early/late register errors fell from 210/154 to
122/75 cents, absolute log duration from .0709 to .0317, spectral balance
from 2.47 to 1.25 dB and periodicity from .0257 to .0225. This diagnostic
uses observed training targets. Only text predictions enter validation.

## Text-only playback

Freeze all arms before opening validation recordings. Use 30 mixed
passages on tracks 5, 110, 211 and 326. Average errors equally over 108
regions. Word pitch compares only shared voiced halves across each panel.
Register uses the paired halves of each reader against the original.
The labels below describe regions beginning with a reporting phrase,
which can include following narration.

| Model | Early / late register MAE (cents) | Word pitch MAE (cents) | Word duration MAE (ms) | Balance MAE (dB) |
| --- | ---: | ---: | ---: | ---: |
| Inverted | 190 / 153 | 215.30 | 35.17 | 2.50 |
| Direct | 187 / 152 | 218.11 | 34.94 | 2.35 |
| Four | 185 / 143 | 212.47 | 34.88 | 2.34 |
| BERT | 176 / 147 | 210.44 | 36.60 | 2.36 |

All three worsened pitch in the 54 quoted regions. On the 15 reporting
regions BERT reduced word pitch error from 202 to 151 cents. Re-rendered
two pitch-only variants restricted to two or three attribution words.
In this panel the mean word pitch error was 215.52 cents for Inverted,
208.88 for Direct Tag and 208.59 for BERT Tag. The paired 95% passage
bootstrap interval for BERT Tag minus Inverted was −11.48 to −2.82 cents.
Reporting regions reached 154 and 152 cents respectively. Quoted pitch
and all durations stayed unchanged. This follow-up reused the same data.

I listened to active-level matched excerpts with Cori first, followed by
the two synthetic voices in random order. Direct Tag was closer in six
of fifteen comparisons and BERT Tag in four, with one tie each. Several
were very close. The lower voice sometimes suited “he repeated” but
“I asked” after “What has happened?” already sounded subdued. The
speaker still lacked Cori's contrast between distress and quiet narration
in “He's dead”. Black Beauty pauses were also much shorter here because
this quotation panel flattens paragraph breaks. In fresh pairs I heard
small shifts on “she asked” and “said the man”. Neutral controls were
identical for both limited variants. Four changed neutral speech too,
without a convincing advantage. No obvious clicks or loops. Single
listener, repeated prompts. No promotion or long training run.

## Pronunciation repair

During listening I heard “I tank you”. The dictionary favours a dental
stop which normalizes to /t/. For thank, thanks, themes, thieves, theory,
theories, theorem and theorists select the available /θ/ alternative
when the normalized entry matches exactly. I checked training excerpts
11-0021, 20-0106, 224-0125 and 02-0029. In eight randomized new pairs
I preferred the fricative in all eight. The Thomas/tank and Thames
controls remained sample-identical. CPU and streaming playback preserved
the contrast. I also checked Direct Tag on CPU.

## Reproduce

Use the [lab build](../../docs/control-lab.md) through Inverted. The style recordings
preceded the dental repair. For exact earlier pronunciations use cori.py
from commit 51f9f95 with the style hooks in this change and omit the
DENTALS entries. Keep all outputs local.

```bash
w=local/cori-speech
python -m experiments.neural.style_data local/style-training
python -m experiments.neural.style_targets local/style-training
python -m experiments.neural.style_trials local/style-training/targets.pt "$w/style-pilot"
python -m experiments.neural.style_reconstruction local/style-training/inverted "$w/style-pilot/four" local/style-reconstructed
python -m experiments.neural.style_data local/style-valid --models "$w"/{inverted,style-pilot/{direct,four,bert}}
python -m experiments.neural.style_score local/style-valid inverted direct four bert
python -m experiments.neural.style_data local/style-tags --models "$w"/{inverted,style-pilot/{directTag,bertTag}}
python -m experiments.neural.style_score local/style-tags inverted directTag bertTag
python -m experiments.neural.style_listening local/style-tags directTag local/style-matched --seed 670339224873800171
python -m experiments.neural.style_listening local/style-tags bertTag local/style-matched-bert --seed 11050763991555332718
for m in inverted style-pilot/{directTag,bertTag,four}; do
  python -m experiments.evaluation.modern_readings "local/style-new/${m##*/}" attention --models "$w/$m" --prompts experiments/protocols/modern-register.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs local/style-new/{inverted,directTag}/attention local/style-ab-directTag --seed 15917416815860132583
python -m experiments.evaluation.listening_pairs local/style-new/{inverted,bertTag}/attention local/style-ab-bertTag --seed 17798194757355346355
python -m experiments.evaluation.listening_pairs local/style-new/{inverted,four}/attention local/style-ab-four --seed 706387205446475288
# Render once before and once after the dictionary repair.
python -m experiments.evaluation.modern_readings local/dental-after neural --prompts experiments/protocols/modern-dental.json --corpus "$w/dash-joins/four-books/clips.json"
python -m experiments.evaluation.listening_pairs local/dental-{before,after}/neural local/dental-ab --seed 2771955909097519670
```
