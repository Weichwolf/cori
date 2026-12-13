# Preserving voiced periodicity during decoder training

[Training on phone transitions](neural-acoustic-boundaries.md) improved
spectral motion across some joins, while voiced portions lost harmonicity.
This trial asks whether a waveform loss can preserve the periodicity of the
parent reader while retaining the gain at phone boundaries.

Compare the same Join loss with and without a periodicity floor. For each
active pitch frame, compute normalized correlation between two 512-sample
Hann-weighted windows one local pitch period apart. Interpolate the fractional
sample offset. Estimate pitch and harmonicity on the parent Vocos waveform
using Praat. Apply the floor where parent HNR is at least 10 dB, period
correlation is at least .55, and four frames of edge context are available.
Penalize a reduction in correlation greater than .04. Apply twice this loss
on one passage of the four-passage batch every fourth update, where the
existing Vocos reanalysis already runs. The waveform feature is used only
during fitting and selection.

Keep the fixed 512 inventory passages for fitting and 128 for inner
validation, with a deterministic 32-passage subset for waveform validation.
These subsets contain 148,540 and 9,270 eligible waveform frames. Each arm
fits the same 1,125,584 decoder parameters. Compare seeds 873 and 874 and
checkpoints at 120, 240, 480 and 720 updates. Both arms use the same inner
selection criterion, adding .8 times the floor violation to the earlier
weighted acoustic score. On the RTX 3060 the fits took 10.02–11.16 s per arm
and seed once the targets were ready. Peak allocation was 1,181 MiB.

| Selected model | Seed | Step | Mel error | Envelope error | Join motion error | Floor violation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Join | 873 | 720 | .70797 | .31550 | .46786 | .00427 |
| Join with periodicity floor | 873 | 480 | .70920 | .31592 | .46930 | .00260 |

The floor reduces the inner waveform penalty by 39%. The ordinary Join fit
has lower errors on the three inner spectral diagnostics.

## Text-only checks

Freeze the waveforms and controls for 16 [held development paragraphs from
The Scarlet Letter](../protocols/scarlet-letter-periodicity.json) before
retrieving and verifying the recordings from archive sections 18 and 26.
Compare the base reader, Intervals pitch, the earlier Join fit, and the two
new arms with Vocos. All four readers that use the Intervals pitch predictor
have byte-identical controls and gain envelopes. Score only paragraphs for
which the text anchors and forced alignment pass.

Fifteen paragraphs passed, with 821 words, 5,024 shared voiced points,
1,933 shared strongly harmonic points and 1,008 matched phone boundaries.
Word duration error was 24.92 ms for all readers. The table reports pooled
medians. HNR error is the absolute difference from the reference.

| Reader | Word mel dB | F0 cents | Boundary motion dB | Vowel–consonant motion dB | HNR error dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 5.639 | 121.115 | 4.239 | 4.106 | 3.777 |
| Intervals pitch | 5.663 | 116.757 | 4.254 | 4.143 | 3.852 |
| Earlier Join | 5.641 | 115.458 | 4.248 | 4.103 | 4.269 |
| Join | 5.625 | 116.234 | 4.210 | 4.069 | 4.044 |
| Join with periodicity floor | 5.633 | 114.189 | 4.270 | 4.066 | 3.901 |

The floor lowers mean per-passage HNR error by .122 dB relative to matched
Join. A descriptive 95% paired bootstrap interval is [−.179, −.068] dB.
The paired word mel difference is +.000 dB [−.009, +.009], and the
boundary motion difference is +.002 dB [−.021, +.026]. Compared with
Intervals pitch, the floor lowers mean passage word mel error by .029 dB
[−.049, −.011] and adds .163 dB HNR error [+.032, +.279]. The largest
improvement in HNR relative to matched Join is on passage `618-019`
(−.340 dB). The largest motion regression is on `626-013` (+.093 dB).

On the earlier 64 development passages, the floor also reduces median HNR
error from 3.815 to 3.680 dB relative to matched Join. Intervals pitch scores
3.572 dB. Median word mel error is 5.309 dB with the floor, 5.326 dB with
matched Join and 5.331 dB with Intervals pitch. The floor remains an
experimental checkpoint. The held panel still exceeds the word mel and
pitch targets. The main CLI default requires a listening review before any
promotion.

The CPU CLI rendered 3.25 s of 22.05 kHz mono speech from a new sentence.
The four [modern prompts](../protocols/modern-periodicity.json) were rendered
locally with level-matched, blinded pairs. The listening session could not
deliver the audio to the reviewer. Audibility of the measured differences
remains open.

## Reproduction

Follow [the earlier trial](neural-acoustic-boundaries.md) to obtain the cache
and comparison checkpoint. Run the updated study from the repository root.

```bash
. local/env.sh
r=local/periodicity-guard
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
p=experiments/protocols/scarlet-letter-periodicity.json
pitch=local/cori-speech/catalog-92/sources/secret-agent-v2/word-balance/intervals/ordinary.pt
mkdir -p "$r"
python -m experiments.neural.acoustic_boundaries fit local/acoustic-boundaries/cache.pt "$r/fit" --protect-periodicity
python -m experiments.neural.acoustic_boundaries select "$r/fit" "$r/play" --pitch "$pitch"
models=(--model base local/cori-speech/neural/neural.pt --model pitch "$pitch"
        --model prior local/acoustic-boundaries/play/join/attention.pt)
for m in join periodicity; do models+=(--model "$m" "$r/play/$m/attention.pt"); done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 18 26
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
python -m experiments.evaluation.acoustic_boundary_score "$r"
```
