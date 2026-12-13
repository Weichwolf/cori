# Harmonic balance in ordinary readings

Retain the paragraph checkpoint and correct the pronunciation of Reuben.
The proposed spectral correction slightly improved band energies but left
the periodic fraction almost unchanged in free readings. Listening did
not establish a consistent preference.

## Inventory screen

Use the [phonation cache](neural-phonation.md) and the corrected inventory.
Take the 2,936 clauses of at least 16 frames in the earlier inner split
(first SHA256 byte of clip ID below 35). Synthesize on aligned phone clocks
without the half-word pitch residual. Reserve byte values below 7 for
inner scoring, leaving 2,346 training and 590 inner clauses. The frozen
parent already knows these chapters. All four validation tracks remain
outside this fit.

Use 40 ms Hann windows. Correct normalized autocorrelation for window
overlap and search for a lag in the 85–420 Hz range. Weight spectral
power by a raised cosine peaking at harmonics of that period, scaled by
confidence from .25 to .90. The complement estimates residual power.
This soft assignment is approximate, especially during consonants.
Sum both components in six bands with edges at 75, 500, 1000, 2000,
3500, 5500 and 7500 Hz. Median estimated harmonic fractions on the inner
split were as follows.

| Phone group | Frames | Recording | Reader |
|---|---:|---:|---:|
| Vowel | 43,061 | .931 | .927 |
| Sonorant | 18,732 | .936 | .935 |
| Sibilant | 12,482 | .025 | .000 |
| Other fricative | 6,726 | .087 | .004 |
| Stop | 19,978 | .165 | .070 |

Fit bounded ±5 dB gains to cached waveform power, conditioned on 80
predicted mel bands, pitch and voicing. Shared has six outputs, Split and
Wide have twelve. Use one SiLU hidden layer of width 48 or 128 for Wide.
Exclude padding, silences and three edge frames. Normalize by mean active
clause energy. Minimize absolute dB errors in total and separated bands,
plus five times the harmonic fraction error, half the profile error and
.07 times squared gain. AdamW .004, gradient norm limit one, length buckets
of about 8,192 frames, 500 steps. Seeds 489–491. Score 20 fixed resampled
inner batches of about 4,096 frames, seed 489. Split seed 489 separated
error at steps 0/50/150/500 was 4.049/3.974/3.944/3.936 dB. Final ranges
were 3.945–3.958 for Shared, 3.933–3.941 for Split and 3.929–3.941 for
Wide. Nine RTX 3060 fits took 1.90–2.09 seconds each and up to 183 MiB
allocated after cache preparation.

## Free playback

Average gains across seeds. On each predicted waveform, interpolate power
gains in frequency, mix by the harmonic mask and apply the square root to
the complex spectrum. Overlap-add only the difference with Hann window
normalization. Preserve unmodified phase. Freeze text, frames, gains and
WAVs for all variants before scoring validation. Compare active energy per
word on separate predicted and aligned clocks, normalized by mean word
energy within each passage. Average equally across 27 paragraph passages
(855 words). These short-band diagnostics differ from the log-mel target.

| Model | Band MAE dB | Separated MAE dB | Fraction MAE | Profile MAE dB |
|---|---:|---:|---:|---:|
| Paragraph | 3.337 | 3.405 | .05980 | 1.827 |
| Shared | 3.274 | 3.363 | .06024 | 1.738 |
| Split | 3.265 | 3.357 | .05974 | 1.702 |
| Wide | 3.265 | 3.358 | .05971 | 1.716 |

Split improved separated energy in 21/27 passages, paired bootstrap change
−.07 to −.02 dB (95%, 10,000 passage draws, seed 463). The effect on
harmonic fraction was negligible. A gain cannot restore a component with
zero estimated power. I heard little difference in the two anonymous,
level-matched panels of 12 new texts each. The first split evenly. CPU
playback of “There were footsteps on the stairs” was clear. No obvious
clicks or repeated audio. On matched book comparisons, 05-0069-11 had the
largest initial band improvement yet missed the natural breath after
“series”. The largest regression, 211-0000-6, still sounded rushed after
“At the window”. Voice identity and timing differences dominated the
small changes in brightness. One listener and reused validation passages
limit conclusions.

## Dictionary finding

The largest initial absolute band error was 326-0004-9. I heard three
syllables in “Reuben” versus two in the recording. Check the independent
training readings 325-0000, 325-0007 and 325-0008. All three squeezed
/iː j ʉː/ to 30 ms per phone. Cori says /ɹ ʉː b ə n/. Compare both /ə/
and /ɛ/ endings in “And Reuben was at once dismissed”, “Reuben sent
me a message this morning” and “I asked Reuben to wait outside”.
The reduced ending was closer. Repair only the exact UK dictionary form
in the clause reader. Preserve other pronunciations. Re-render all arms
after the fix for the table above. The diagnostic passage informed the
repair and cannot independently confirm generalization.

Scan training words for three adjacent phones lasting 10–30 ms each
at the same offset in at least three occurrences and at least half of
the matching alignments. Six additional words qualified, including
“instruments” and “supernatural”. Short phones alone do not establish
an error, so no other entries changed.

## Reproduction

Use the [lab setup](../../docs/control-lab.md) and the repaired mel overlay.

```bash
w=local/cori-speech
python -m experiments.neural.phonation_data local/source-frames.pt
python -m experiments.neural.phonation_cache local/source-frames.pt local/source-pred.pt
python -m experiments.neural.source_cache local/source-{frames,pred,bands}.pt
python -m experiments.neural.source_trials local/source-bands.pt "$w/source-net"
python -m experiments.neural.source_playback local/source-book "$w"/source-net/{shared,split,wide}.pt --book
python -m experiments.neural.source_score local/source-book shared split wide
python -m experiments.neural.source_playback local/source-modern "$w"/source-net/{shared,split,wide}.pt
python -m experiments.neural.source_playback local/source-extra "$w"/source-net/{shared,split}.pt --prompts experiments/protocols/modern-source-extra.json
python -m experiments.evaluation.listening_pairs local/source-modern/{base,split} local/source-blind --seed 13431328602986339514
python -m experiments.evaluation.listening_pairs local/source-extra/{base,split} local/source-extra-blind --seed 17866367403355290889
CUDA_VISIBLE_DEVICES='' python -m experiments.neural.source_playback local/source-cpu "$w/source-net/split.pt"
python -m experiments.neural.phone_floor
CUDA_VISIBLE_DEVICES='' ./cori.py neural 'I asked Reuben to wait outside.' -o local/reuben-cpu.wav
```
