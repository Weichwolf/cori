# Sentence context on the acoustic decoder clock

Free [Mel inversion](neural-vocos-inverted-mel.md) substantially improved
reconstruction with known acoustics. The input-only adapters recovered
little of that gain on new text. Here the acoustic decoder receives the
original phone and prosody representation and learns sentence context
before predicting the spectrum.

## Matched continuation

Start from the anchor .35 seed 853 Vocos reader. Train the existing
prosody conditioning projection, five acoustic decoder blocks and Mel
head. Freeze the timing, text and pitch networks. Compare the local
decoder with two equally sized context modules at its input. Project
hidden states to 128 channels, pool by group, apply a local depthwise
convolution and four-head self-attention over the groups, then broadcast
the bounded residual onto the frame clock. The output projection starts
at zero.

| Arm | Decoder context |
| --- | --- |
| Local | Existing temporal decoder |
| Uniform | Six-frame groups, about 70 ms per group |
| Phone | One group per phone, using its text-predicted extent at inference |

Use the existing aligned inventory loaders and chapter splits. The
four-book cache contains 9,626 fitting units and 311 internal validation units.
The Secret Agent and Seacole inputs add 3,722 and 1,436 inventory units.
Alternate these sources every fourth update. The four-book source
supplies the other three. All arms see matched draws under seeds 891
and 892. Use AdamW at .00007, a 4,096-frame batch budget, and 700 updates.

Keep the earlier band-dependent mixture of parent and recorded Mel
targets. Low bands use more of the original reader's spectrum. Higher
bands use more of the recording. Apply the same Mel and adjacent-frame
losses to all three arms. Every fifth update also renders one fitting
passage on its predicted phone clock through the anchored
Vocos decoder. Add .22 times text-clock Mel MAE, .25 times decoded
waveform Mel MAE and .35 times drift of the harmonic-to-residual ratio
from the parent. Cached parent Mel uses half precision. The drift at
step zero therefore has a small residual.

The separate text-clock cache contains 191 training passages and
52 inner passages. Select 13 evenly spaced inner passages for the
waveform check, and use 20 fixed internal aligned batches. Choose
among steps 100, 350 and 700 on aligned Mel MAE plus .25 times
text-clock waveform Mel MAE and .35 times harmonic drift. Record step
zero as the common reference. The fitting recordings supply targets
only within their inventory splits. Reserved references enter after
the text-only comparison is frozen.

## Internal results

| Decoder | Trainable parameters | Selected updates 891 / 892 | Aligned Mel MAE | Text-clock waveform Mel MAE | Harmonic drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting reader | — | 0 | .66762 | .79549 | .00884 |
| Local | 1,138,640 | 700 / 350 | .66640 / .66638 | .79451 / .79043 | .10994 / .11057 |
| Uniform | 1,255,312 | 100 / 700 | .66680 / .66630 | .79144 / .79263 | .11011 / .10892 |
| Phone | 1,255,312 | 350 / 100 | .66738 / .66596 | .79224 / .79080 | .10786 / .10114 |

The scores use natural-log units. These updates make small improvements
in waveform Mel MAE on the predicted clock and produce larger
departures in harmonic balance. The starting reader has the lowest
combined internal score. Local seed 892 has the lowest waveform
Mel MAE among the selected fits. The six runs took
26.6–32.4 s each on an RTX 3060, up to 2,630 MiB allocated, excluding
inventory loading and preliminary runs. The pause interrupted the
second phone seed. Replay that seed from its initialization and use
the new run's complete curve for checkpoint selection. Replayed scores
at the earlier checkpoint differ slightly from the interrupted run.

## Held readings

Select eight new paragraphs of 48–160 words across sections 20 and 24
of The Scarlet Letter. Exclude all previously reserved paragraph
indices and sort the remaining passages by SHA-256 of
`acoustic-phone-context-v1:{section}:{index}`. Replicate on the prior
ten-passage voiced Seacole panel. All three decoder arms and both seeds
use the same text-derived timing controls and the same Vocos projection.
Freeze the outputs from text before opening the corresponding reference
for each panel. [Scarlet Letter protocol](../protocols/scarlet-letter-phone-context.json) · [Seacole protocol](../protocols/seacole-inverted-mel.json)

Five Scarlet Letter passages align for scoring, covering 551 words.
The locator missed endpoints at `620-037` and `624-012`. The exact
word-tier check excluded `620-015`. All ten Seacole passages align,
covering 1,356 words. Control and gain files match byte for byte between
readers. Median duration errors are 22.29 and 20.84 ms respectively.
All rendered PCM stays below the limiter.

| Panel and metric | Parent | Local 891 / 892 | Uniform 891 / 892 | Phone 891 / 892 |
| --- | ---: | ---: | ---: | ---: |
| Scarlet Letter word Mel, dB | 5.744 | 5.755 / 5.710 | 5.700 / 5.707 | 5.714 / 5.733 |
| Scarlet Letter F0 error, cents | 119.44 | 118.08 / 119.44 | 119.44 / 119.44 | 119.44 / 119.44 |
| Scarlet Letter strongly voiced HNR error, dB | 4.049 | 4.257 / 4.204 | 4.182 / 4.244 | 4.220 / 4.287 |
| Seacole word Mel, dB | 5.337 | 5.330 / 5.324 | 5.328 / 5.331 | 5.313 / 5.334 |
| Seacole F0 error, cents | 95.94 | 96.20 / 96.20 | 96.20 / 97.56 | 93.60 / 95.67 |
| Seacole strongly voiced HNR error, dB | 3.770 | 3.702 / 3.868 | 3.794 / 3.744 | 3.798 / 3.788 |

The table uses pooled medians. Comparing passage means after averaging
the two seeds, the phone arm changes word Mel error by −.004 dB
[−.008, +.001] on Scarlet Letter and −.015 dB [−.023, −.006] on Seacole.
Uniform groups and the local fit also improve on Seacole. The two
books supply 1,346 and 3,240 common HNR points. The phone arm's mean
passage HNR error changes by +.061 dB [−.015, +.127] and +.038 dB
[−.010, +.089]. Intervals use 10,000 paired passage draws with seed
881882. These small changes across books provide limited evidence
for a benefit specific to phone grouping.

Level-matched original and synthetic WAVs are available for `716-020`, the
largest improvement in passage Mel error for the phone arm, and
`719-012`, the largest regression. Direct audio input was omitted
by the session, so perceived voice quality remains unverified.
The phone reader with seed 892 renders a fresh, two-sentence prompt
into 7.419 s of CPU audio. The first block arrives 3.900 s after
startup with stdin open. Fragmented and single-write input yield
byte-identical PCM.

## Reproduction

Rebuild the [text-clock cache](neural-mel-scales-waveform.md) with the
same parent, or use the exact saved cache from that experiment.

```bash
. local/env.sh
r=local/acoustic-phone-context
s=local/cori-speech/catalog-92/sources
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
python -m experiments.neural.acoustic_context_trials \
    "$parent" local/mss-waveform/cache.pt "$r/scored-fit" \
    --secret "$s/secret-agent-v2/inventory" --seacole "$s/seacole/inventory"

models=(--model parent "$parent")
for arm in local uniform phone; do
    for seed in 891 892; do
        name=$arm-$seed
        models+=(--model "$name" "$r/scored-fit/$name.pt")
    done
done

p=experiments/protocols/scarlet-letter-phone-context.json
b="$s/scarlet-letter-v2"
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" "${models[@]}"
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/scarlet-frozen" "$r/scarlet-scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
```

For Seacole, switch the edition and protocol in both commands. Pass
`--aligned-reference local/vocos-inverted-mel/seacole-scored` instead
of the Whisper model when scoring.
