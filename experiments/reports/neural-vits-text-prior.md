# VITS text-prior fitting through the waveform decoder

The [longer VITS continuation](neural-vits-waveform-coverage.md) reduced
impulse flags and left a substantial gap between posterior
reconstruction and the waveform predicted from text, even when the
text prior used the recorded clock. This experiment tests whether
the text prior can learn from the waveform it produces through the
existing inverse flow and generator.

## Training and timing controls

Start with the third epoch of the longer-window continuation. Freeze
the text encoder, stochastic duration predictor, inverse flow, decoder
and prior log scale. Learn an additive linear projection from the
frozen text hidden states to the prior mean, initialized to zero.
Fold the resulting 37,056 coefficients into the existing projection.
The exported model uses the same layers and duration predictor.

Use the same checked Piper inventory and cached phonemes. Reserve two
inventory chapters per book by SHA-256 rank of
`vits-text-prior-v1:{track}`. In each book, take the first 160 eligible
examples from the remaining chapters and eight from the reserved
inventory chapters by the corresponding example-ID rank. This gives
960 fitting passages from 111 chapters and 48 inner passages from 12
other chapters. The two folds contain 387,540 and 17,730 recorded
frames. The frozen text clocks contain 284,886 and 13,066 frames.
Verify each selected audio hash and prepare the cache in 91.3 s on
an RTX 3060.

On each inventory example, freeze the original monotonic alignment
from the parent, its encoder states, and the duration prediction with
zero noise. Use the posterior mean after the forward flow as the
latent target. Measure the spectral objective in the waveform after
the frozen inverse flow and decoder. On the predicted clock, map the
recorded Mel sequence within each matched token using linear
interpolation. Each token stays inside its own reference span. Exclude
the first and last eight frames from the waveform loss to limit
padding effects.

| Arm | Training supervision |
| --- | --- |
| Latent | Smooth L1 in the prior space on the recorded clock |
| Aligned waveform | Waveform Mel L1 on the recorded clock plus .25 times the latent loss |
| Predicted waveform | Waveform Mel L1 on the predicted clock plus .25 times the latent loss |

All runs add .12 times mean squared correction. Train with AdamW at
.0005 for 300 updates of four passages, using matching draws per seed
across the arms. Repeat with seeds 921 and 922. Select the checkpoint
at update 60, 160 or 300 on the mean whole-passage Mel L1 on the
inner predicted clock plus .2 times the aligned counterpart. The
starting checkpoint is an independent comparison arm.

| Arm | Selected updates 921 / 922 | Latent Smooth L1 | Recorded-clock Mel L1 | Predicted-clock Mel L1 |
| --- | ---: | ---: | ---: | ---: |
| Starting checkpoint | 0 | .02494 | .71528 | .77773 |
| Latent | 60 / 160 | .02419 / .02402 | .69977 / .69712 | .76971 / .76836 |
| Aligned waveform | 300 / 300 | .02682 / .02664 | .67422 / .67352 | .75801 / .75879 |
| Predicted waveform | 300 / 300 | .02704 / .02713 | .67796 / .67592 | .75393 / .75550 |

The selected native waveform losses average over the 48 inner
passages. The predicted-clock waveform arm has the lowest
predicted-clock Mel error in both seeds. The latent arm has the
lowest prior-space error. The six fits take 5.6–39.0 s each with
3,230 MiB peak allocated on the RTX 3060. A waveform-fit snapshot
shows 99 percent device utilization and 7,696 MiB of device memory
in use. Verify that only the mean rows of the prior projection
change in the saved checkpoints.

## Reserved narration

Predeclare eight [new Seacole excerpts](../protocols/seacole-vits-text-prior.json)
from sections 15, 17, 18 and 19. Take two previously unselected
paragraphs of 50–250 words per section by SHA-256 rank under
`vits-text-prior-v1:{section}:{index}`. Replicate on the 12
[Scarlet Letter excerpts](../protocols/scarlet-letter-vits-waveform-coverage.json)
from the longer-window study, using the same Cori + Vocos comparator
there. Freeze the full text-only panel before accessing either reference.
Compare the six fits with the same parent and the shared UK word
alignment. VITS uses zero noise and .4 seconds of sentence silence.

All 20 passages align, with 1,302 common words on Scarlet Letter and
1,551 on Seacole. Each of the seven VITS readers has the same sample
count on every passage. Common-pitch scores use the 7,052 and 9,007
points voiced by the original and every compared reader.

| Panel and pooled median | VITS parent | Latent 921 / 922 | Aligned waveform 921 / 922 | Predicted waveform 921 / 922 | Cori + Vocos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scarlet Letter Mel, dB | 5.896 | 5.880 / 5.854 | 5.843 / 5.870 | 5.852 / 5.857 | 5.211 |
| Scarlet Letter F0, cents | 117.82 | 116.23 / 115.46 | 114.69 / 113.19 | 113.19 / 114.69 | 102.47 |
| Scarlet Letter word duration, ms | 50 | 50 / 50 | 50 / 50 | 50 / 50 | 30 |
| Seacole Mel, dB | 5.618 | 5.592 / 5.589 | 5.624 / 5.583 | 5.612 / 5.606 | — |
| Seacole F0, cents | 107.56 | 107.56 / 107.56 | 102.47 / 103.70 | 101.87 / 102.47 | — |
| Seacole word duration, ms | 40 | 40 / 40 | 40 / 40 | 40 / 40 | — |

Average the two seeds and weight the paired passage means equally.
The predicted-waveform Mel change is −.073 dB [−.104, −.039] on Scarlet
Letter and −.004 dB [−.017, +.010] on Seacole. The aligned-waveform
change is −.059 dB [−.084, −.032] and +.002 dB [−.012, +.017],
respectively. The latent arm changes by −.038 dB [−.051, −.024] and
−.022 dB [−.041, +.0001]. Intervals use 10,000 paired draws at seed 921922.

The predicted-waveform arm reduces common-point pitch error in both
seeds and both books. Its reference voicing coverage falls from 84.78
percent to 82.90–83.28 percent on Scarlet Letter and from 85.32 percent
to 83.22–83.41 percent on Seacole. The common-point metric gives each
reader the same support. The coverage loss is relevant separately.
The predicted-waveform arm's P90 Mel drops from 8.156 to 7.972–8.005 dB
and from 7.731 to 7.608–7.646 dB. The two panels contain 21 parent
impulse flags and 19/18 for the predicted-waveform fits. These are
events for listening review. Timing error remains above the 30 ms
development target for all VITS arms on both books.

## Playback and listening

The best internal predicted-waveform fit, seed 921, generates 9.282 s
of new speech on CPU in 1.854 s including model load. The open-pipe
test emits PCM after 1.518 s while stdin is still open. Fragmented
and complete input produce the same 426,960 PCM bytes. The two fresh
prompts about a replaced file and a tram ride have sample-identical
lengths across parent and candidate. They are in the blind listening
queue.

The largest gains and largest regressions in mean Mel distance for
the predicted-waveform arm occur at `606-006` and `606-026` on
Scarlet Letter and `718-013` and `715-001` on Seacole. Keep these
level-matched excerpts with the text-only outputs. The session omitted
direct audio input for the offered samples. Voice identity and audible
quality are still open for this candidate.

## Reproduction

Use the [Piper environment](neural-vits-pilot.md#environment-and-fitting)
and the [longer waveform coverage run](neural-vits-waveform-coverage.md#reproduction).

```bash
. local/env.sh
r=local/vits-text-prior
old=local/vits-waveform-coverage
parent="$old/window-32768/metrics/version_1/checkpoints/coverage-02.ckpt"
export PYTHONPATH="$PWD/local/vits-piper/deps:$PWD"
mkdir -p "$r"
python -m experiments.neural.vits_text_prior prepare \
    "$parent" "$old/data" "$old/cache" "$r/prepared.pt"
python -m experiments.neural.vits_text_prior fit "$parent" "$r/prepared.pt" "$r/fit"
mkdir -p "$r/onnx"
for checkpoint in "$r"/fit/*.ckpt; do
    label=$(basename "$checkpoint" .ckpt)
    onnx="$r/onnx/$label.onnx"
    python -m piper_tts.train.export_onnx --checkpoint "$checkpoint" --output-file "$onnx"
    cp "$old/onnx/vits-epoch-3.onnx.json" "$onnx.json"
done
```

Use `vits_panel.extend_frozen` with the verified Scarlet Letter parent
and Cori + Vocos from `$old/scarlet/frozen`. On the new Seacole panel,
use `vits_panel.piper_audio` and `vits_panel.write_manifest` to
freeze the parent and six checkpoints. Use
`willows_score.references` for the new panel and the previous
`$old/scarlet-reference` for the replication. Pass both panels through
`vits_panel.alignment_input` and `realign_book.realign` with the UK
dictionary. Evaluate the common word indices, and compute common-pitch
errors at shared voiced points using `compare_book.spectral_measure`.
