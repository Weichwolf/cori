# Can reconstruction compensation improve new readings?

Train a bounded correction to the mel spectrum through the existing
HiFi-GAN decoder. This separates the task of reconstructing a measured
spectrum from the task of predicting Cori's delivery from text.

## Reconstruction experiment

Use contiguous complete passages of 90–440 vocoder frames. Exclude
development and locked chapters. Use the chapter groups from passage
history and hash-order the passage keys. Take the first 192 fitting and
48 internal passages. Fit on 725.74 seconds. Recover the original 44.1 kHz
recording from the inventory clip offset and clause boundaries, then
downsample to 22.05 kHz. Compute the 80-channel log mel input at the
vocoder's 256-sample hop. The first run used 16 kHz alignment audio. It
was stopped before scoring when the source bandwidth mismatch became
apparent.

Train the existing Colour head with width 64 and the frozen vocoder.
Draw three complete passages per update, extending mel padding with the
last valid frame. Exclude padding and three frames at either edge.
Optimize mean level-adjusted log mel error through the waveform and
a .1 squared penalty on the mel correction. Spectrum adds a .4 penalty
on log magnitude from three STFT sizes (256, 512 and 1,024 at a quarter
window hop), measured up to 7.5 kHz. Train HiFi-GAN operations in BF16,
with FP32 analysis, AdamW at .001 and gradient norm cap one. The decoder
weights and reader weights stay frozen.

Select on the first 30 internal passages by mel error plus .4 times
multi-resolution error. The table gives the errors in dB at steps
0 / 25 / 75 / 150. Each run took 28–30 seconds on the RTX 3060 with
2.7 GiB peak allocated. The Mel trial used seed 801 and the Spectrum
trial used seed 802 for subsequent rendering.

| Loss | Seed | Log mel error | Multi-resolution error |
|---|---:|---|---|
| Mel | 801 | 2.323 / 2.254 / 2.232 / 2.223 | 4.401 / 4.373 / 4.367 / 4.362 |
| Mel | 802 | 2.323 / 2.253 / 2.232 / 2.224 | 4.401 / 4.374 / 4.366 / 4.363 |
| Spectrum | 801 | 2.323 / 2.262 / 2.239 / 2.229 | 4.401 / 4.374 / 4.367 / 4.360 |
| Spectrum | 802 | 2.323 / 2.256 / 2.237 / 2.225 | 4.401 / 4.371 / 4.364 / 4.360 |

Evaluate on all 48 internal passages, including the 30 used to
select checkpoints. In the table, use the original mel, the earlier
Detail 344 generator adaptation, and Spectrum before the original
decoder. All inputs come from recorded spectra for this diagnostic.
Mean profile error is the absolute error in the level-adjusted per-band
mean. Within each active phone class use equal weight for each frame.

| Diagnostic | HiFi-GAN | Detail 344 | Spectrum |
|---|---:|---:|---:|
| Passage mean log mel error, dB | 2.314 | 2.255 | 2.221 |
| Mean profile error, dB | .763 | .459 | .518 |
| Vowel log mel error, dB | 2.338 | 2.276 | 2.233 |
| Fricative log mel error, dB | 2.007 | 1.927 | 1.924 |
| Stop log mel error, dB | 2.500 | 2.406 | 2.423 |
| Recorded voiced vowel points within 100 cents (of 5,100) | 4,898 | 4,908 | 4,926 |
| Mean absolute HNR error, dB | 2.082 | 2.091 | 2.018 |

HNR uses strongly harmonic voiced reference vowels. Support differs
slightly across variants (4,310 / 4,321 / 4,317 frames). These
reconstruction measures describe what survives the vocoder when the
recording supplies the acoustic inputs.

## Text-only validation

Freeze all readers before opening the development recordings. The
three renderers use identical text-derived phone frames and voice
controls. The only added network is the mel correction. Compare
level-adjusted word spectra and pitch on common voiced points. The
first 64 passages and remaining 109 passages both come from the
existing development chapters. They are separate passages, with
shared books and some shared chapters. The locked excerpts stay unused.

Values below are medians over words or shared voiced points. Columns
with two values give the first and second panels in that order.

| Metric | Inverted | Mel | Spectrum |
|---|---:|---:|---:|
| Word mel, dB | 5.428 / 5.428 | 5.374 / 5.371 | 5.378 / 5.376 |
| Pitch error, cents | 112.95 / 119.44 | 111.73 / 117.82 | 111.73 / 118.08 |
| Relative word level error, dB | 1.545 / 1.558 | 1.576 / 1.574 | 1.587 / 1.575 |
| Absolute HNR error on strong voiced points, dB | 3.738 / 3.787 | 3.692 / 3.748 | 3.649 / 3.707 |

Word durations are identical, with errors of 20.68 / 22.38 ms. The
panels cover 1,869 / 2,905 words, 12,147 / 18,409 shared pitch points
and 4,577 / 7,028 common strongly harmonic reference points.
Mel improves the mean word spectral error on 60 of 64 and 104 of 109
passages. The mean improvement is about .04 dB on each panel. The
paired passage bootstrap intervals for Spectrum minus Inverted are
[−.05, −.03] and [−.04, −.03] dB. In 326-0001-10,
Spectrum improves the passage mean from 6.649 to 6.537 dB. In
211-0056-735 it raises the mean from 5.469 to 5.492 dB. The matching
excerpts were exported at the same active level. Direct listening
was unavailable in the tool output, so no preference can be reported.
The experimental head rendered full and streamed CPU WAVs. The spectral
gain transfers to text, but it is small and relative level error rises
slightly. Neither reconstruction loss warrants a change to the default.
Keep the checkpoints for direct comparison during further prosody work.

## Reproduction

```sh
. local/env.sh
p=local/vocoder-recon-replay
w=local/cori-speech
mkdir -p "$p/new"
python -m experiments.neural.vocoder_reconstruction "$p/full"
python -m experiments.neural.vocoder_resolution "$p/full"
python -m experiments.neural.vocoder_compare "$p/dev" "$p/full"
python -m experiments.neural.vocoder_compare "$p/confirm" "$p/full" --remainder
for m in inverted mel spectrum; do
  f="$p/full/$m"
  if [ "$m" = inverted ]; then f="$w/$m"; fi
  python -m experiments.evaluation.modern_readings "$p/new/$m" attention --models "$f" \
    --prompts experiments/protocols/modern-vocoder-reconstruction.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.neural.repeat_pairs "$p/blind" --models "$p"/new/{inverted,spectrum}/attention --seed 297179957530
t='There were three seats left in the theatre, all in the front row.'
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 ./cori.py attention "$t" --models "$p/full/spectrum" -o "$p/cpu.wav"
printf '%s\n' "$t" | CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 ./cori.py attention --stream \
  --models "$p/full/spectrum" -o "$p/cpu-stream.wav"
```
