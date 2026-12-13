# Breathing in long gaps and restoring rounded consonants

The CLI uses the Air decoder with a learned estimate of the sound inside
long pauses and an extended UK pronunciation table. See the [lab
setup](../../docs/control-lab.md) for training and selection. Neither change predicts
the location of an unprinted break.

## Estimating breath strength

I listened to eleven amplified inventory gaps. They included faint room
noise, clear breaths near the beginning and some residual speech. Silence
labels alone cannot identify inhalations. Train on nonvoiced interior
frames of silence phones of at least 30 mel frames within retained clauses.
Exclude the first and last six frames. Average seven adjacent log spectra
per target to reduce variation from individual noise peaks.

The 32,704-parameter network sees word and punctuation features, length,
position and distances to both ends. It predicts a median spectrum and
an ordered 80th percentile. Minimize mean absolute error against the
target per example (L1) plus twice the upper quantile pinball loss. There
are 467,784 eligible training frames and 15,283 validation frames across
the same four reserved inventory tracks. Both runs used AdamW, batch
size 2,048, 2,000 steps and 352 MiB peak GPU allocation during the fit.
Loading and feature extraction are excluded from timing.

| Seed | Validation L1 at 1 / 250 / 500 / 2000 | Selected step | Upper quantile coverage | RTX 3060 seconds |
|---|---|---:|---:|---:|
| 322 | 1.144 / .518 / .527 / .548 | 250 | 84.3% | 3.84 |
| 323 | 1.151 / .526 / .526 / .541 | 500 | 83.1% | 3.78 |

The full upper estimate sounded too loud on short commas. The selected
variant, Long 322, leaves gaps through 50 frames (580 ms) unchanged. From
50 to 80 frames it increases the contribution of the new model linearly.
The final log spectrum supplied to the [Air network](neural-air.md) is 60%
of the way from median to upper prediction. This is a listening choice.
The original voice and its quiet-region mask are retained.

After text-only synthesis, measure the strongest 60 ms window between
700 and 4500 Hz inside each aligned gap, trimming 70 ms per edge. Normalize
to the 90th percentile of 20 ms broadband energy in each reading. Compare
only gaps at least 300 ms long on both sides, using the same baseline
alignment for all generated variants with identical timing. This energy
proxy can pick up fricatives and does not establish that a breath occurred.

| Model | Mean absolute error dB | Mean signed error dB |
|---|---:|---:|
| Air 322 | 4.91 | +1.54 |
| Median 322 | 4.76 | +1.68 |
| Upper 322 | 7.53 | +6.84 |
| Upper 323 | 7.62 | +6.86 |
| Long 322 | 4.99 | +2.05 |
| Long 323 | 5.09 | +2.09 |

Each comparison covered 52 gaps. The long variant trades a small increase
in average error for a more audible early breath in long sentence breaks.
I preferred Long 322 on five of six additional anonymous pairs, including
the market, station and email passages. The original Air version was more
convincing on the short “Wait” passage. The pair seed was 8678410391135404591
with Air as the first folder. Preferences in alphabetical order were A, A,
A, B, A, A. This is a single exploratory listening pass.

## Pronunciation

The market prompt exposed “square” sounding like “scare”. The alignment
frontend collapses secondary rounding. Recover the winning dictionary
entry's rounded positions with the existing labial expansion and insert
/w/ explicitly for playback. Correct the missing intervocalic /r/ in
“squirrel” by analogy with the plural. For “amiable”, two dictionary
entries tie and all twelve training occurrences favor /ej/. The selected
table contains 641 variants including the previous 38. No alignment
dictionary changes were made.

On six more level-matched anonymous pairs I preferred the updated table
for all six (alphabetical choices B, B, A, B, B, A, seed 13191350036383403715,
Long first). “Between twelve and twenty”, “twins” and “square” became
distinct. The 0047 original and synthesis now agree on the onset of
“amiable”. The breath after “mine” is still softer than Cori's.
The new table changed the median aligned mel error from 5.58 to 5.59 dB
on 859 development words. Both versions measured 108.92 cents and 30 ms.
The duration ratio remained .983. A fresh theatre prompt worked on CPU,
GPU and streaming. The ten-text streaming run took 6.12 seconds for 51.2
seconds of audio, with a 31.5 ms median warm first block.

## Reproduction

After the lab setup, use fresh output directories. Keep all recordings local.

```bash
w=local/cori-speech
for name in air322 median322 upper322 upper323 long322 long323 air-glides; do
    python -m experiments.evaluation.reading_trials "$w/$name/attention.pt" "$w/test-$name"
done
for group in first long glides; do
    case "$group" in
        first) variants=(median322 upper322 upper323) ;;
        long) variants=(long322 long323) ;;
        glides) variants=(long322 air-glides) ;;
    esac
    python -m experiments.evaluation.reading_alignment "$w/inhale-$group" "$MFA_ROOT_DIR/pretrained_models" \
        "$w/test-air322" "${variants[@]/#/$w\/test-}"
done
python -m training.fit.inhale_trials "$w/inhale-first" test-{air322,median322,upper322,upper323}
python -m training.fit.inhale_trials "$w/inhale-long" test-{air322,long322,long323}
for pair in breathing:air322 breathing:long322 glides:long322 glides:air-glides; do
    python -m experiments.evaluation.modern_readings "$w/$pair" attention --models "$w/${pair#*:}" \
        --prompts "experiments/protocols/modern-${pair%:*}.json"
done
python -m experiments.evaluation.listening_pairs "$w"/breathing:{air322,long322}/attention "$w/breath-pairs" --seed 8678410391135404591
python -m experiments.evaluation.listening_pairs "$w"/glides:{long322,air-glides}/attention "$w/glide-pairs" --seed 13191350036383403715
```
