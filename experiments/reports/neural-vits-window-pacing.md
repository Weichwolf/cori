# VITS waveform windows and speech rate

Continue the [VITS pilot](neural-vits-pilot.md) at its fixed epoch-ten
checkpoint, using the same 768 utterances and internal split. Start each
fork with a fresh optimizer and seed 418. The two runs change the decoder
window from 8,192 samples to 16,384 samples, about .372 and .743 seconds at
22.05 kHz. They keep the architecture, batch size and update count fixed.
Both use BF16, eight epochs of 91 training batches, .00010 generator and
.00008 discriminator learning rates, and .995 epoch decay.

The RTX 3060 ran the short window in about 291 seconds and the long window
in 358 seconds, measured from creation of the voice config to the last
checkpoint. The added decoder exposure was approximately .65 and 1.30
passes over the sampled waveform. The internal mel validation estimates
below use the window of each run. Evaluate both final checkpoints as
declared before fitting.

| Window in samples | Validation mel by epoch |
| ---: | --- |
| 8,192 | .4363, .4664, .4341, .4562, .4534, .4659, .4711, .4665 |
| 16,384 | .4395, .4621, .4357, .4418, .4436, .4577, .4570, .4548 |

Use the [pilot environment and training command](neural-vits-pilot.md#environment-and-fitting)
with the overrides below. Put the pilot epoch-ten `state_dict` in the
warm-start file. Pass the same model segment size to the trainer and
allow Piper's data configuration to inherit it.

```sh
--model.warmstart_ckpt local/vits-duration/pilot-epoch-10-weights.ckpt \
--model.segment_size "$window" --trainer.max_epochs 8 \
--model.learning_rate .00010 --model.learning_rate_d .00008
```

## Reserved passages

The comparison uses four readers. Cori + Vocos and the pilot epoch-ten
reader anchor the earlier results. The two eight-epoch continuations
test decoder context without switching the inference lengths. The
[Seacole XIX](../protocols/seacole-vocos-projection-parts.json) and
[Secret Agent XIII](../protocols/secret-agent-vocos-band-anchor.json)
sets repeat the pilot's paired passages. The
[Scarlet Letter](../protocols/scarlet-letter-combined-readers.json)
set adds chapters outside both VITS fitting and the earlier VITS
comparison. Freeze every model from text alone before opening reference
audio. Apply the same UK MFA alignment to all readers and originals.

Export the two final checkpoints as described in the pilot. Use
`experiments.evaluation.vits_panel`, passing the three ONNX files with
separate `--piper LABEL ONNX` options. Use the joint reader experiment's
`local/combined-readers/scarlet-scored` as the aligned Scarlet Letter
reference. Keep the original development protocols and splits fixed.

Score 25 of the 32 frozen paragraphs. The retained reference alignments
support eight Seacole, six Secret Agent and eleven Scarlet Letter passages.
All four readers match the same 2,426 words. F0 uses the points voiced in
both the reader and the original.

| Set | Reader | Mel median / P90 (dB) | F0 median (cents) | Voiced coverage | Duration median / P90 (ms) | Word time ratio | Impulse flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seacole | Cori + Vocos | 5.07 / 7.09 | 88.80 | 90.8% | 20 / 80 | 1.009 | 4 |
| Seacole | Pilot | 5.88 / 7.96 | 114.69 | 85.8% | 40 / 130 | .814 | 16 |
| Seacole | 8,192 | 5.71 / 7.98 | 120.83 | 84.0% | 40 / 120 | .860 | 12 |
| Seacole | 16,384 | 5.82 / 8.03 | 122.26 | 83.3% | 40 / 120 | .862 | 9 |
| Secret Agent | Cori + Vocos | 5.26 / 7.39 | 111.73 | 91.8% | 20 / 90 | .979 | 6 |
| Secret Agent | Pilot | 6.04 / 8.32 | 128.30 | 86.3% | 60 / 170 | .767 | 6 |
| Secret Agent | 8,192 | 5.96 / 8.31 | 131.55 | 86.4% | 40 / 150 | .821 | 11 |
| Secret Agent | 16,384 | 5.98 / 8.21 | 128.30 | 86.6% | 40 / 150 | .817 | 5 |
| Scarlet Letter | Cori + Vocos | 5.16 / 7.10 | 94.89 | 91.1% | 20 / 80 | .964 | 7 |
| Scarlet Letter | Pilot | 5.90 / 8.07 | 117.82 | 85.3% | 60 / 160 | .776 | 19 |
| Scarlet Letter | 8,192 | 5.91 / 8.14 | 116.23 | 83.9% | 50 / 140 | .820 | 16 |
| Scarlet Letter | 16,384 | 5.95 / 7.98 | 115.85 | 84.5% | 50 / 150 | .819 | 7 |

Both continuations reduce the underestimation of speaking time. The short
and long windows largely agree on duration and spectral error. Under equal
paragraph weights the longer window changes mean matched word mel by
+.020, −.021 and +.020 dB across the three sets. All three 95% bootstrap
intervals include zero, using 10,000 paragraph draws per set at seed 418.
The longer window reduces impulse flags from 39 to 21 across the three
panels. The flags mark events for listening review. Cori + Vocos retains
the lowest median spectral, timing and F0 errors in each set.

## Inventory rate calibration

Use six pilot samples per inventory book in the manifest's fixed seeded
order. Render the 16,384-sample model at length scales 1.00 and 1.25.
Force-align both waveforms and the original inventory clips with the same
UK dictionary. Sum the matched word durations for each utterance, then
estimate where generated and original word time meet from the slope
between the two probes. Use the median estimate within each book and the
median across books. The range .85–1.40 limits extrapolation. All 36
inventory utterances matched. The raw and 1.25 probes reached .873 and
.986 median word time ratios. The equal-book fit chose 1.326. Freeze
both inference renders from text before opening the evaluation recordings.

```sh
r=local/vits-duration
model="$r/onnx/segment-16384.onnx"
python -m experiments.evaluation.vits_pacing local/vits-piper/data "$model" "$r/pacing"
scale=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["length_scale"])' "$r/pacing/pacing.json")
python -m experiments.evaluation.vits_panel \
    local/cori-speech/catalog-92/sources/scarlet-letter-v2/book.txt "$r/pacing-scarlet" \
    --edition scarlet-letter --protocol experiments/protocols/scarlet-letter-streamed-pauses.json \
    --baseline local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt \
    --piper raw "$model" --piper paced "$model" --piper-length paced "$scale" \
    --aligned-reference local/streamed-pauses/scarlet-scored
```

The pacing comparison uses separate Scarlet Letter passages from
sections 4, 14 and 16.

| Reader | Matched words | Mel median / P90 (dB) | F0 median (cents) | Voiced coverage | Duration median / P90 (ms) | Word time ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cori + Vocos | 2,148 | 5.15 / 7.31 | 97.84 | 89.0% | 20 / 90 | .956 |
| VITS raw | 2,147 | 5.90 / 8.11 | 115.46 | 82.6% | 40 / 150 | .814 |
| VITS calibrated | 2,147 | 6.03 / 8.41 | 117.82 | 82.8% | 40 / 120 | .975 |

With the same matched words and equal paragraph weights, calibration lowers
mean absolute duration error by 10.69 ms in aggregate, with all twelve
paragraphs improving. The 95% paragraph bootstrap interval for the reduction
is 7.07–14.65 ms. Mean word mel error rises by .128 dB [.098, .153], with
an increase in all twelve paragraphs. The rate setting corrects aggregate
speaking time and improves the duration tail. The spectrum and F0 findings
leave listening and a jointly trained pace correction as open work.

## CPU and listening evidence

Five new prompts yielded 24.09 seconds of audio for epoch ten, 26.59
seconds for the short continuation and 26.37 seconds for the long
continuation. All three finished in 2.36–2.44 seconds including model load.
The long continuation emitted the first PCM while the text pipe was
still open after 1.55 seconds and matched all 539,320 PCM bytes from the
same input sent in one call.

In the initial blind listening round, one listener preferred
Cori + Vocos on all five audiobook excerpts and split the two new prompts.
On the 87 words heard in the audiobook excerpts, Cori + Vocos had lower
median word F0 error in five of five clips, lower median word-duration
error in four and lower median mel distance in four. This agreement
supports retaining the selected reader. The excerpt count, two chapters
and single listener constrain generalization. The comparisons change the
architecture and cannot identify the cue behind the preference.

Queue five new-text comparisons of the two continuations and four
new-text comparisons of raw versus calibrated length from the same
checkpoint. Each pair uses randomized order and matched active levels.
Personal audio input remains unavailable in this session.

One listener completed both rounds. The long window won two of five
pairs, the short window won one, and two tied. The original rate won
three of four comparisons with the calibrated rate. The one slower
preference came on the cooking instructions. Its duration change was
similar to changes on two prompts that favored the original rate.
The result led to a second blind round with a 1.15 length scale, close
to halfway between 1.0 and 1.326 on a logarithmic scale. These new
prompts cover instructions, a question, narration and an update.

## Pace on the Cori + Vocos reader

Test a separate ten-percent duration increase on the Cori + Vocos
reader. After predicting the phone clock, round each spoken phone's
frame count to 1.10 times its original count. Preserve silence counts.
Transfer the old features by nearest relative frame rank and recompute
each phone's duration and within-phone position. Freeze both complete
readings from text and verify identical pause counts before scoring.

One listener split four modern comparisons 2–2. The slower reading
won on the announcement and dialogue prompts. On the held Seacole
and Secret Agent panels, median word-duration error goes from 22.79
to 34.06 ms and from 23.01 to 33.81 ms respectively, on 1,419 words
combined. Mel distance rises from 5.302 to 5.323 dB and from 5.549
to 5.589 dB. Sentence gap errors match. The current evidence supports
testing variation in pace by context.
