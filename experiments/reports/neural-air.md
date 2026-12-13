# Neural decoding of sustained pauses

Air combines [Diction](neural-phrase.md) with the seed 322 pause decoder.
The [current default](neural-inhale.md) extends this model.
The words, frame counts and predicted spectrogram are unchanged. This stage
addresses pitched noise during an existing pause. Predicting where Cori
inhales remains open.

## Diagnosis

For the message and train prompts, the middle of each long pause had a
maximum predicted voicing probability near .001. The synthesized waveform
still had a narrow peak at 344.5 Hz, four times the vocoder frame rate.
Mean absolute changes between adjacent predicted log-mel frames were .008
and .009. The training median for the middle of long gaps was .283.
In a separate decoder probe, replacing 48 original mel frames with their
mean concentrated power into a narrow peak. Adding small random variations
reduced that concentration. This suggested a separate waveform generator
for quiet regions.

## Training

Use the [lab setup](../../docs/control-lab.md). Extract trailing silence phones at
least 350 ms long from the inventory clause list. Drop eight mel frames
at each edge. This gives 9,874 training pauses and 314 validation pauses
from tracks 5, 110, 211 and 326. No development or locked chapter is used
for fitting.

The decoder learns from 12-frame crops within these pauses. A nine-frame
average approximates the smooth input from text. An MLP predicts positive
gains for 128 independent Gaussian values per frame. A transposed convolution
with 1,024-sample kernels and 256-sample stride generates the waveform.
There are 157,952 additional learned parameters. The objective compares
the waveform's log-mel spectrum with the training recording. Add equal
weights for frame error and the absolute time-averaged error per band,
plus .3 times the absolute deviation from .283 in frame-to-frame change.
Use AdamW with a cosine schedule from .003 to .0001. Each evaluation
uses the same 12 validation batches of 64 crops.

| Seed | Step 1 / 500 / 2000 validation frame MAE | Final band MAE | Final change | RTX 3060 fit seconds |
|---|---|---:|---:|---:|
| 322 | 1.089 / .426 / .411 | .220 | .268 | 8.23 |
| 323 | 1.090 / .430 / .413 | .221 | .269 | 7.89 |

Peak allocated memory was 171 MiB excluding the text and speech networks.
At inference the only inputs are predicted features and reproducible noise
seeded from the text. Retain the speech waveform for gaps under 24 frames.
In longer gaps, fade into the new waveform between five and nine frames
from each edge, reducing the mix near strong spectral peaks. The same
sentence-level layer is sliced at absolute positions for streaming.

## Text-only evaluation

Compute power in the mean 256-sample cycle relative to total AC power.
This measures repetition synchronous with the vocoder's hop, including
all harmonics. Short noisy segments can also have nonzero cycle power.
Compare identical regions of at least 28 frames after trimming eight frames
on both sides. Levels are raw decoder RMS in dB relative to full scale
before WAV normalization. Report medians.

| Texts | Gaps | Cycle power dB, original decoder / 322 / 323 | Level dB, original decoder / 322 / 323 |
|---|---:|---|---|
| Ten modern prompts | 8 | −2.72 / −17.29 / −17.72 | −76.49 / −72.70 / −72.67 |
| 32 chapter-six passages | 59 | −3.85 / −14.50 / −13.61 | −69.02 / −66.64 / −66.83 |

The audit checked every sample outside the mix envelope for exact equality
before normalization. On 859 jointly aligned words, Diction and Air 322
both measured 5.58 dB median mel error and 30 ms median duration error.
Pitch was 109.96 and 109.67 cents respectively. Gap MAE was 17.01 and
17.05 ms. Small changes are consistent with alignment variability.

In anonymous comparisons of four modern multi-sentence prompts I preferred
the quieter-sounding breaks in message A, train B, dialogue B and narrative
B. All four were Air 322 (pair seed 16147666508504895558, Diction supplied
first). This is one listening pass. In 0047, the strongest initial repetition,
the pause after “mine” lost its pitched tail, but the original intake of
breath is clearer and “amiable” still sounds wrong. The louder gap in 0099
sounded breathy. CPU and GPU playback of a new station passage both sounded
clean. Two GPU renders matched byte for byte. Sentence streaming produced
51.2 seconds of speech in 6.08 seconds including startup, first PCM after
2.78 seconds, warm median first block 31 ms. Peak block difference was
1.65 PCM counts against decoding the same mel at once.

## Rebuild and compare

After training in the lab setup, use fresh destinations. Reuse the Diction
reports and development renders from the phrase comparison.

```bash
w=local/cori-speech
for seed in 322 323; do
    model="$w/air$seed/attention.pt"
    python -m training.fit.air_trials "$model" "local/air-$seed.json"
    python -m experiments.evaluation.modern_readings "$w/new-air$seed" attention --models "$w/air$seed"
    python -m experiments.evaluation.reading_trials "$model" "$w/test-air$seed"
done
python -m experiments.evaluation.listening_pairs "$w"/new-{diction,air322}/attention "$w/air-pairs" --seed 16147666508504895558
python -m experiments.evaluation.reading_alignment "$w/air-first" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-{diction,air322,air323}
python -m experiments.evaluation.stream_trials local/new-air-stream
```
