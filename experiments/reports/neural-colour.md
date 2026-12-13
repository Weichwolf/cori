# Learning timbre through the waveform decoder

Keep [Context](neural-context.md) in the CLI. Broad improved the spectral
measurements consistently. I could not establish a listening advantage.

## What is missing?

On inventory clip 01-0016, replay through frozen HiFi-GAN using the recorded
mel spectrum kept much of Cori's articulation. Free reading had softer
sibilants and flatter modulation. Across 23,103 active inventory frames the
mean temporal standard deviation of log magnitude in mel bins 12–23 was
14.6 dB in recordings, 14.2 dB in vocoder replay and 12.8 dB for the model on aligned training clocks.
Bins 24–39 gave 13.6, 13.4 and 11.7 dB. Replay is a diagnostic only.
Text trials never supply recorded spectra, durations or pitch to the reader.

## GPU screen

Freeze Context and HiFi-GAN. Cache Context predictions on aligned phone
clocks for 21,036 complete inventory units and 687 validation units. Fit a
bounded correction just before HiFi-GAN. Bias learns 80 constants. Frame,
Rank and Broad learn 80 → 64 → 80 with SiLU and 10,384 parameters.
All start at identity. The correction is limited to ±0.8 natural log units
and fades out in quiet gaps.

Differentiate through the generated waveform, STFT and mel filters. Score
active frames above −4.5 peak log mel, excluding three frames at either
edge. Subtract the mean log gain per clause. Minimize absolute errors in
magnitude and seven-bin smoothed magnitude plus 0.5 times the mean spectral
profile error, 0.35 times the log RMS profile error, 0.15 times the absolute
gain shift and 0.15 times the mean square correction. Rank adds 1.5 times
the per-bin distance of sorted frame magnitudes. Broad also adds 1.5 times
the relative log RMS error across six regions of 12, 12, 16, 15, 15 and 10
mel bins. This targets the excessive treble cut heard in early trials.

Run 250 AdamW updates with gradient norm capped at one, cosine decay from
0.002 (Bias 0.04) to 0.0001, BF16 generator and FP32 analysis. Sample
intact units in buckets up to 512 frames (20,581 training, 673 validation),
targeting 384 frames per training batch. Use six fixed validation batches
(seed 331) for checkpoint selection by the sum of the first four scores
and weighted optional terms. Evaluate all 687 units in full precision.
Broad took 15–16 seconds per fit on the RTX 3060, excluding preparation
and full scoring, with about 2.4 GiB peak allocated. Its seed 332 quick
validation broad error at steps 1, 50, 150 and 250 was 1.92, 1.68, 1.76
and 1.70 dB. There is little evidence for a much longer fit.

| Model | Step | Aligned magnitude | Envelope | RMS profile | Sorted levels | Text mel | Text pitch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context | — | 6.278 | 4.168 | 3.259 | 2.886 | 5.43–5.44 | 101.87 |
| Bias 331 | 150 | 6.250 | 4.145 | 3.043 | 2.815 | — | — |
| Frame 331 | 150 | 6.242 | 4.137 | 2.998 | 2.858 | 5.33 | 101.27 |
| Frame 332 | 250 | 6.225 | 4.125 | 2.981 | 2.821 | 5.35 | 101.27 |
| Rank 331 | 150 | 6.264 | 4.174 | 3.027 | 2.752 | 5.36 | 101.27 |
| Rank 332 | 250 | 6.250 | 4.159 | 2.998 | 2.735 | 5.37 | 101.87 |
| Broad 331 | 150 | 6.265 | 4.173 | 3.015 | 2.759 | 5.33 | 100.39 |
| Broad 332 | 250 | 6.257 | 4.172 | 2.981 | 2.738 | 5.33 | 101.27 |

Errors in dB except pitch in cents. The final two columns use separate
text-only chapter 6 renders with all 859 words aligned. Context varied
by 0.01 dB between alignments. Both Broad runs retained 30 ms median
word error. Across 32 passages Broad 332 reduced median mel error in
27, with mean paired change −0.106 dB (bootstrap 95% interval −0.154 to
−0.065). Pitch change was inconclusive (−0.13 cents, interval −2.07 to
+1.82). Broad slightly worsened aligned envelope and gain error.

An independent calculation on active audio in the delivered WAVs compares
mean-centred power profiles and 19 quantiles per band without time alignment.
Broad 332 improved both on all 32 passages, from 2.681 to 2.121 dB and
2.016 to 1.797 dB. These scores cannot establish voice identity.

## Listening decision

I compared active-level matched anonymous pairs. Preferences were weak.
Frame 332 and Rank 332 each won 3/8 on modern-colour, Frame 331 won 2/8
on modern-colour-check. Some consonants sounded muted. Both voices stumbled
on “circle” and “inside” sounded like “insaid”. Broad 332 won 4/6 on
modern-breathing and 2/8 on modern-colour-check (beach and rain).
The prompts were outside training, but familiar from previous comparisons.
This is one listener's exploratory test with repeated material.

In original-first triples with Broad 332 and Context, I preferred Broad's
clarity on 06-0010, the largest improvement. Context sounded better on
06-0006, the largest regression, and warmer on 06-0102, a pitch outlier.
Both compressed the break after “oblivion”, weakened the last syllable of
“Beaufort” and missed the pitch reset after “nurses”. I heard no new clicks
or loops in these examples. Cori's changes of emphasis remain much clearer.
Prioritize phrase dynamics and articulation before scaling spectral correction.

## Reproduction

After the [lab setup](../../docs/control-lab.md), use fresh directories. The initial
screen applied the correction regularizer to the replicated final frame in
padded tails. All audio metrics excluded padding. Omit --extend-penalty
to exclude padding from the regularizer too.

For a quick repeat add --variants broad --seeds 332. A clean GPU rerun
reached 1.449 dB broad error over all validation units versus 1.445 in
the initial run and 1.791 for Context. With the regularizer masked it
reached 1.446 dB. The effect reproduced within a few hundredths of a dB
despite non-identical optimization trajectories. Listening results and
text-only scores above refer to the initial checkpoints.

```sh
w=local/cori-speech
r=$w/colour
python -m experiments.neural.voice_colour "$r" --extend-penalty
for name in context broad332 broad331 frame331 frame332 rank331 rank332; do
    folder="$r/$name"
    if [ "$name" = context ]; then folder="$w/context"; fi
    python -m experiments.evaluation.reading_trials "$folder/attention.pt" "$r/test-$name"
done
python -m experiments.evaluation.reading_alignment "$r/read" "$MFA_ROOT_DIR/pretrained_models" \
    "$r"/test-{context,broad331,broad332}
python -m experiments.evaluation.paired_readings "$r/read" test-context
python -m experiments.neural.colour_playback "$r/book" "$r"/test-{context,broad332,broad331} \
    --seed 3909662155527646032
for name in context broad332; do
    folder="$r/$name"
    if [ "$name" = context ]; then folder="$w/context"; fi
    python -m experiments.evaluation.modern_readings "$r/new-$name" attention --models "$folder" \
        --prompts experiments/protocols/modern-colour-check.json
done
python -m experiments.evaluation.listening_pairs "$r"/new-{context,broad332}/attention "$r/pairs" \
    --seed 2721646551908813972
```

The playback tool scores every folder and randomizes only the first two
after the original. For the other modern comparisons use the same model
order, Context first. Seeds were 8476251768545341317 for Broad 332 on
modern-breathing, 10790774147942203859 for Frame 331 on modern-colour-check,
9185433978424805741 for Frame 332 and 4933342953926107489 for Rank 332
on modern-colour.
