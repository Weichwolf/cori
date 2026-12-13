# Word endings before pauses

Select Ending for the neural reader. Two small neural ensembles adjust
pitch and loudness at words immediately before a predicted internal gap
of at least 120 ms. Keep word timing, pause locations and the next word's
pitch controls unchanged. The adjustment is local. The acoustic network
can still affect neighbouring frames. Streaming only sees internal pauses
within the released chunk.

## Experiment

Use [the previous reader](neural-phrasing.md). Order multi-clause inventory
passages by SHA256 of clip ID plus starting frame. Freeze controls, gains
where applicable and waveforms from text for 384 training passages. Use
the existing alignment only to derive targets. For each word adjacent to
a predicted gap, measure log duration, pitch in cents over each voiced
half with at least two frames on each clock, and mean square level in dB.
Subtract the passage median from the level difference to cancel file gain.
Use the recorded minus generated residual. Both clocks exclude silence.
Pitch comes from Praat on generated PCM and the inventory F0 track.

Hold out training clips with first SHA256 byte below 51 for early stopping.
The fit and inner split have 1,661 and 356 distinct word positions. Before
gaps the fit median residuals are +0.002 log duration, −9 and +85 cents,
+0.51 dB. After gaps they are −0.016, −57 and −61 cents, −0.73 dB.
The median timing bias is small even though individual errors can be large.

Train one hidden SiLU layer on lexical and clause features, neighbouring
predicted gap lengths capped at one second and two pause flags. Use zero
initial output weights, bounded tanh outputs and smooth L1 with beta 0.5
after scaling by 0.2 log duration, 173.12 cents per pitch output and 4 dB.
Mask invalid pitch. Average the four normalized absolute errors across
seeds for selection. AdamW at 0.015, full batches, seeds 501–504. Twenty
RTX 3060 fits and sixteen refits. Four fits per mode took 0.40–1.07 seconds
and 19–20 MiB allocated for this stage. Waveform preparation dominates.

| Mode | Width | Step 0 | 5 | 15 | 40 | 100 | Refit step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 32 | .7871 | .7623 | .7629 | .7750 | .8167 | 5 |
| Wide joint | 96 | .7871 | .7607 | .7673 | .7773 | .8409 | 5 |
| Pitch | 32 | .7871 | .7641 | .7635 | .7745 | .8001 | 15 |
| Level | 32 | .7871 | .7814 | .7819 | .7841 | .7940 | 5 |
| Duration | 32 | .7871 | .7880 | .7915 | .7978 | .8097 | 0 |

Average predictions over the four refits. Separate uses both pitch outputs
and the level model. Ending uses the same weights with only the later pitch
output and the word gain before a gap. Interpolate pitch between quarter
and three-quarter word positions, then smooth across five frames. Apply
level only over speech with the existing 50 ms smoothing after the vocoder.

## Free readings

Use tracks 5, 110, 211 and 326 as development data. Freeze each arm before
scoring against recordings. Compare only pitch halves available for every
arm of each panel. These are mean absolute errors near pauses. They cannot
establish the whole-book pitch target. The first 64 passages motivated
the narrower Ending variant. The other 109 passages were scored separately
after that choice. These chapters have been used in earlier experiments.

| Panel | Reader | Log duration | Early cents | Late cents | Relative dB |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 | Layout | .1171 | 176.32 | 156.15 | 2.136 |
| 64 | Wide | .1173 | 183.00 | 149.31 | 2.003 |
| 64 | Separate | .1171 | 178.83 | 145.91 | 2.022 |
| 64 | Ending | .1171 | 177.10 | 147.04 | 2.067 |
| 109 | Layout | .1356 | 200.78 | 167.43 | 2.159 |
| 109 | Ending | .1356 | 199.89 | 157.54 | 2.119 |

In the second panel, 104 passages contained 551 eligible words. Late pitch
error improved in 73 passages. The paired 95% interval from 10,000 passage
resamples was −13.71 to −5.95 cents over 524 shared halves. For words
immediately before gaps it fell from 146.81 to 128.19 cents (278 halves).
On sentences of at least 18 words it fell from 157.57 to 143.84 cents.
Shorter sentences moved from 183.01 to 179.21 with an interval spanning
zero. Passage edges can truncate sentences. The level interval of −0.09
to +0.01 dB also spans zero.

## Listening

I heard anonymous, active-level matched pairs on twelve contemporary
prompts. Separate had six slight preferences against five for Layout,
with one identical pair. Ending had five against four with three ties
including one identical pair. These are repeated prompts and one listener.
I liked Ending on the date and the clause ending in “dark”. The shopping
list was still choppy. Neither treatment added pause positions. I heard
no clicks or loops. I chose Ending for the repeated pitch improvement and
smaller changes to the start of the next phrase. Listening alone was close.

In matched original and synthetic readings I heard clearer continuation
at “arch”, excessive space after “me”, and much less surprise in “What
has happened?” than the recording. Some large pitch errors on “a” and
“that” sounded much smaller than the figures suggest, possibly octave
tracking. The worst late pitch regression on the second panel was
“attention”. I heard the synthetic narrator sustain the end more than
Cori. Both versions rushed the hesitation in “But I, I have lost everything”
and missed the grief in her voice. Voice identity and dramatic range still
need work.

I heard “railwee” during playback. The UK entry ends in a long i.
Inventory readings 201-0082, 202-0047 and 209-0013 all have the diphthong.
Match the normalized dictionary entry after dark L conversion and preserve
custom variants. Re-render the three affected validation passages in all
arms. No sampled training passage contained this word. I heard “railway”
in CPU playback and streaming after the fix.

On the new panel 56.12 seconds took 8.97 seconds including startup, first
PCM at 4.34 seconds and median warm first block at 107 ms. Sample counts
matched. Peak decoder block difference was 3.96 PCM16 units.

## Reproduce

Use the [lab setup](../../docs/control-lab.md) through Layout and fresh destinations.

```bash
w=local/cori-speech
python -m experiments.neural.cadence_data local/cadence-train
python -m experiments.neural.cadence_trials local/cadence-train "$w/cadence-joint"
python -m experiments.neural.cadence_data local/cadence-valid --models "$w"/{layout,cadence-joint/{separate,wide,ending}}
python -m experiments.neural.cadence_score local/cadence-valid layout separate wide ending
python -m experiments.neural.cadence_data local/cadence-rest --remainder --models "$w"/{layout,cadence-joint/ending}
python -m experiments.neural.cadence_score local/cadence-rest layout ending --remainder
for m in layout cadence-joint/separate cadence-joint/ending; do
  python -m experiments.evaluation.modern_readings "local/cadence-new/${m##*/}" attention --models "$w/$m" \
    --prompts experiments/protocols/modern-cadence.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs local/cadence-new/{layout,separate}/attention local/cadence-ab-separate --seed 4131982025393990479
python -m experiments.evaluation.listening_pairs local/cadence-new/{layout,ending}/attention local/cadence-ab-ending --seed 10899227859579990115
cp "$w/cadence-joint/ending/attention.pt" "$w/neural/neural.pt"
CUDA_VISIBLE_DEVICES='' ./cori.py neural 'When we reached the railway station, the last train had gone.' -o local/cadence-fixed.wav
python -m experiments.evaluation.stream_trials local/cadence-pipe --prompts experiments/protocols/modern-cadence.json
```
