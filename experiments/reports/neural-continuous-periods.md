# Selected streaming timing within one quotation

Use the installed Inverted reader with HiFi-GAN and the frozen
[period predictor](neural-quoted-periods.md). Only change periods between
two quoted words within the same quotation and paragraph. A closing and
reopening quote cancels the edit even if both words are marked as spoken.
Keep the reporting phrase, question, exclamation and paragraph clocks.
The stream can emit the first six frames of decay and hold the rest
of an open quotation's period gap until it sees the next sentence.
The editor does not wait for that decision on ordinary narrative periods.

The new local neural default is Quiet. Its three networks use the same
lexical cohesion features and weights as Context. The predicted duration
is identical. Context crossfades in the centre of the editable interval.
Quiet selects the least energetic interval of the required length,
including the 10 ms crossfade and leaving at least 30 ms at both ends
where possible. The signal used to find the cut is the reader's own PCM.
The original model remains at `local/cori-speech/inverted/attention.pt`.

## Evaluation

Reserve 35 previously unused printed paragraphs at 6b5b0eb from three
books in known development chapters. Freeze all 140 streamed readings
before using any reference. Compare the installed baseline, the training
median of 530 ms, Context and Quiet. All three alternatives use online
waveform editing. No additional fitting for this comparison. A subsequent
rebuild from the inventories with the original Inverted parent reproduced
all three configurations and every pause weight exactly.

The 66 eligible gaps all became shorter. Verify sample equality of every
piece of audio outside those gaps, including other pauses and both ends
of every paragraph. Six paragraphs failed text location or coverage and
one had a different aligned word sequence. The remaining 28 paragraphs
contain 56 scored gaps.

| Book | Gaps | Aligned gap MAE ms | Quiet interval MAE ms |
|---|---:|---|---|
| Moving Picture Girls |27|347.5 / 149.7 / 117.8 / 117.8|324.4 / 138.5 / 114.8 / 114.8|
| Secret Agent |24|295.0 / 124.8 / 97.2 / 97.2|288.3 / 135.8 / 105.8 / 105.8|
| Scarlet Letter |5|220.7 / 121.6 / 186.6 / 186.6|184.0 / 148.0 / 220.0 / 220.0|
| All |56|313.7 / 136.5 / 115.1 / 115.1|296.4 / 138.2 / 120.4 / 120.4|

The quiet interval is the longest run of 20 ms windows at least 30 dB
below peak window power near each gap. Give passages equal weight and
resample them 10,000 times. Quiet improved aligned MAE in 26/28 against
baseline (−205.0 ms, 95% interval −248.8 to −159.5) and 21/28 against
Fixed (−23.9 ms, −43.5 to −4.7). Quiet interval errors improved in
23/28 against baseline (−179.7 ms, −230.3 to −125.8) and 16/28 against
Fixed (−18.6 ms, −38.4 to +1.7). Passages share chapters. Scarlet Letter
has only three aligned passages and includes a serious regression.

Within scored gaps, excluding seven frames at either end, median total
energy change was −2.01 dB for Context and −1.12 dB for Quiet. Across all
66 gaps the largest net power removed per deleted sample relative to
mean speech power was −45.3 dB for Context and −46.3 dB for Quiet.
Energy can include background and speech tails. This is weak evidence for
breath preservation. I could not reliably distinguish the edit positions.

Speech metrics are identical across arms at the precision shown.
Median log-mel, pitch and word duration errors are 6.163 dB, 289.2 cents,
24.4 ms on Moving Picture Girls, 6.178 dB, 185.6 cents, 23.8 ms on
Secret Agent and 6.147 dB, 205.0 cents, 28.0 ms on Scarlet Letter.
The pitch and spectral targets remain unmet.

## Listening

I listened at matched levels to gains, regressions and the largest
remaining quiet interval errors against the original per book.

* “That's the joke of it” (821-052) flows into the next sentence much
  better. “Patented” has a distracting vowel and stress. In 823-033
  “There” enters a little early and lacks the original breath and lift.
  Even the shorter pause after “model” in 824-012 sounds too deliberate.
* “Yes. The Embassy people” (511-056) sounds better connected though
  the original voice is much firmer. In 513-195 the shortened hesitation
  before “Am I hard?” weakens an emotional turn. “Blood. Death.” in
  515-016 loses some weight as the second word arrives sooner.
* “Come up hither” (615-008) is more fluid. “Hast thou forgotten it?”
  (620-030) follows too quickly at 430 ms versus 890 ms. The question
  sounds flatter and less intimate. In the unaligned 621-016 I also
  heard the synthetic “Pearl” before and after both edit positions.
  I heard no obvious cut breath, click or loop in these samples.

In shuffled, level-matched CPU readings on new texts, I preferred both
contextual timings on the front door prompt, Fixed on “Please stay”
and either contextual version on the last stop. The voice is recognisable
but still has a uniform rhythm and thin endings. Select Quiet for its
timing and lower energy loss. The reader cannot infer every dramatic
hesitation and the quotation parser can be confused by malformed quotes.

## Streaming and reproduction

The eight control prompts matched the original PCM exactly across all
arms. For Quiet, sending one byte at a time matched full input on all
eleven texts. On one CPU thread with concurrent work, baseline took
58.71 s for 41.49 s audio and Quiet took 61.60 s for 40.14 s. These runs
include initialization and are slower than real time. The installed CLI
produced identical GPU WAVs from text and stdin for the front door test.
Its CPU WAV matched the previously generated Quiet sample. The new
graph converted to a Core ML package on Linux. Native macOS execution
and a complete release rebuild remain unverified. Existing distributed
bundles keep their earlier reader.

Use the [catalogue setup](neural-picture-dialogue.md) and the alignment
environment. The original run reused the preceding frozen heads and
cached isolated word locations at scoring. To rebuild from scratch use
the original four-book checkpoint as the parent throughout.

```bash
set -e
. local/env.sh
r=local/continuous-periods
p=local/cori-speech/inverted/attention.pt
src=local/cori-speech/catalog-92/sources
python -m experiments.neural.quoted_periods "$src" "$p" "$r/heads"
python -m experiments.neural.continuous_periods "$p" "$r/heads" "$r"
for stage in freeze score; do
  for e in moving-pictures secret-agent scarlet-letter; do
    b=$e-v2
    if [[ $e == moving-pictures ]]; then b=$e; fi
    opts=(--edition "$e" --protocol "experiments/protocols/$e-continuous-periods.json")
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/$b/book.txt" "$r/$e-frozen" "${opts[@]}" \
        --vocoder hifi --model baseline "$p" --model fixed "$r/fixed/neural.pt" \
        --model context "$r/context/neural.pt" --model quiet "$r/quiet/neural.pt"
    else
      python -m experiments.evaluation.willows_score "$src/$b" "$r/$e-frozen" "$r/$e-scored" \
        "${opts[@]}" --gaps --harmonics --whisper-model local/whisper-align/small-en
    fi
  done
done
python -m experiments.evaluation.continuous_periods "$r"
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.continuous_stream "$p" "$r"
python cori.py neural --models "$r/quiet" '“Please stay. I shall only be a minute.”' -o "$r/stay.wav"
```
