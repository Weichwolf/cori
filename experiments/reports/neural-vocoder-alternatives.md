# Decoder alternatives and optional speech finishing

Compare the selected SpeechBrain HiFi-GAN with NVIDIA's BigVGAN v2
8 kHz mel checkpoint and BSC-LT's 22.05 kHz Vocos checkpoint. Vocos
predicts spectral magnitudes and phases for inverse STFT. BigVGAN
uses periodic activations and anti-aliasing. Both have the same
frequency bands as Cori when matched to the pinned 8 kHz models.
The first BigVGAN probe used the full-band checkpoint. Its band widths
differed and the degraded results were excluded from comparison.

Cori's mel frames are centered at sample zero. Both candidate
decoders expect a half-hop offset. Interpolate adjacent log-mel
frames for the text-only input. On recorded waveforms also compare
each decoder at its native frame centers. Verify the Slaney filter
matrix, PCM lengths and model checksums. All assets stay local.

## Results

Replay 20 internal training-chapter passages with the measured mel
and the unchanged phone clock. Mean level-adjusted errors are in dB.
The native input uses reflection padding and the 128-sample offset
from the original signal. A predicted mel cannot provide those
extra measurements directly.

| Decoder | Whole mel MAE | Vowel | Fricative | Stop | Strong vowel HNR MAE |
|---|---:|---:|---:|---:|---:|
| HiFi-GAN | 2.301 | 2.304 | 1.980 | 2.523 | 2.032 |
| BigVGAN, interpolated | 1.378 | 1.322 | 1.241 | 1.595 | 1.892 |
| Vocos, interpolated | 1.701 | 1.572 | 1.693 | 2.052 | 1.894 |
| BigVGAN, native | .957 | .948 | .923 | .936 | .853 |
| Vocos, native | 1.650 | 1.540 | 1.661 | 1.899 | 1.724 |

Freeze three readings on 64 development passages. Use identical
acoustic predictions, controls, relative gain and the reader's
separate air signal. The recording is used only for scoring.
Of 1,869 words, report these pooled medians. Use 4,533 common strongly
harmonic points for HNR. The decoder time excludes mel, audio
processing and startup and uses the unfused PyTorch backends.

| Decoder | Word mel dB | Pitch cents | Harmonicity MAE dB | Relative word level dB | GPU time / audio time |
|---|---:|---:|---:|---:|---:|
| HiFi-GAN | 5.428 | 113.19 | 3.715 | 1.545 | .0096 |
| BigVGAN | 5.282 | 110.31 | 3.797 | 1.701 | .0549 |
| Vocos | 5.307 | 111.73 | 3.580 | 1.684 | .0007 |

Mean passage word errors are 5.6228, 5.5139 and 5.5257 dB. Paired
95% intervals against HiFi-GAN are [−.12, −.09] for BigVGAN and
[−.11, −.08] for Vocos. Median reference HNR is 18.825 dB, versus
17.29, 17.895 and 18.426 dB. Higher harmonicity alone cannot establish
a cleaner or more natural sound. Vocos is the first listening candidate
because its harmonicity error also fell and its decoder is small.
BigVGAN has the lowest mel error. Both increase relative level error.
Vocos produced 4.41 seconds of audio in 41 ms of decoder time on the
four-thread CPU after the decoder was loaded. This single offline run
includes the input conversion and excludes the text model. It does
not measure streaming. Audio for eight novel prompts was exported in
balanced level-matched pairs. Direct listening was unavailable, so
the current HiFi-GAN remains the baseline.

## Playback

With the pinned Vocos source and model installed under
`local/vocoder-alternatives`, select the decoder for the local neural
acoustic checkpoint. The CLI supports file export, terminal playback
and raw PCM to a pipe. Retain the checkpoint's text and gain models.

```sh
python cori.py --vocoder vocos "The room was quiet again." -o local/vocos.wav
printf 'The room was quiet again.\n' | python cori.py --vocoder vocos --stream
```

Compare 541 fixed mel frames decoded in one call and in blocks of 17,
48 or 83 frames with up to 32 context frames on each side. Compare the
floating-point output before fades and PCM conversion. The maximum
absolute difference was 0.27 PCM counts on CPU and 0.25 on CUDA,
with the same 138,496 samples in each decode. An open-pipe test
produced 22.05 kHz mono PCM on CPU while stdin remained open.

## Remaining development passages

Repeat the decoder comparison on the other 109 development passages
from the same four books. Freeze all readings before opening their
reference audio. The acoustic checkpoint and word clock are identical
across decoders. Use 2,905 words and 6,940 common strongly harmonic points.

| Decoder | Word mel dB | Pitch cents | Harmonicity MAE dB | Relative word level dB | GPU time / audio time |
|---|---:|---:|---:|---:|---:|
| HiFi-GAN | 5.428 | 119.443 | 3.751 | 1.558 | .0101 |
| BigVGAN | 5.320 | 117.816 | 3.803 | 1.675 | .0555 |
| Vocos | 5.332 | 118.084 | 3.541 | 1.645 | .0008 |

Vocos reduced mel and harmonicity errors again. BigVGAN again had the
lowest mel error. Both increased relative word level error. The operator
preferred the sound of a live Vocos update with the same text model and
no finishing. This was an informal, unblinded impression on one new
utterance. Direct model-side audio input was unavailable.

## Finishing as a separate experiment

Use the same generated speech for every arm. Try +0.7 dB at 260 Hz
with Q .8 and a −1.25 dB high shelf at 5.2 kHz. The next arm adds
15% wet tanh saturation with threshold .28 and four-times internal
oversampling. Preserve sample count and match active speech RMS
using the same 20 ms mask from the dry audio. Apply a shared peak
trim if needed. This comparison uses the EQ and saturation
independently of the decoder comparison. The saturation creates
harmonics and rounds peaks. Oversampling reduces folding of harmonics.
It cannot reconstruct missing input data. Compression can be tested
separately, because relative word level and natural breathing already
need care. The finishing chain is an optional WAV preview.

Render “The signal dropped just as she began to read. When it came back,
the room was quiet again.” from text with both decoders. At matched
active RMS within each decoder, the EQ arm reduced integrated power
above 5.2 kHz by 1.60 dB for HiFi-GAN and 1.64 dB for Vocos. The arm
with saturation reduced it by 2.65 and 2.79 dB respectively. This
measures spectral balance on one generated reading, including
consonants and any decoder artefacts in that band.

## Reproduction

Install optional dependencies into the local decoder folder only and
retrieve the pinned model files. Use the lab environment.

- BigVGAN source revision `7d2b454564a6c7d014227f635b7423881f14bdac`. [NVIDIA implementation](https://github.com/NVIDIA/BigVGAN)
- BigVGAN model revision `a9d8b711c344f3c49cc1a05d0c8b6741cf733aa8`. [8 kHz checkpoint](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_fmax8k_256x)
- Minimal vocoders source revision `88b20d4c1f4c28a90d8666350be30dd32a189520`. [Vocos implementation](https://github.com/lars76/minimal-vocoders)
- Vocos model revision `b4b331d85370cdd94c644b5d1922a27a0b219c15`. [BSC-LT checkpoint](https://huggingface.co/BSC-LT/vocos-mel-22khz)

Place the two sources under `big8/code` and `minimal`. The first model
uses `big8/config.json` and `big8/bigvgan_generator.pt`. The second uses
`vocos/config.yaml` and `vocos/pytorch_model.bin`. The optional Python
dependencies go in `big8/deps`.

```sh
. local/env.sh
weights=local/vocoder-alternatives
python -m pip install --target "$weights/big8/deps" \
  librosa==0.11.0 huggingface_hub==0.28.1 matplotlib==3.10.1
python -m experiments.evaluation.compare_vocoders "$weights/replay" "$weights"
python -m experiments.evaluation.compare_vocoders "$weights/remainder" "$weights" --remainder
python -m experiments.evaluation.speech_finish "$weights/replay/new/vocos/shade.wav" "$weights/finish-replay"
```

Related work includes subband conditioning and magnitude-weighted phase
loss in Interspeech 2026, and a low-delay mel decoder for streaming.
These are candidates for further controlled comparisons. [SCNet](https://www.isca-archive.org/interspeech_2026/xu26e_interspeech.html) · [EffVOC](https://www.isca-archive.org/interspeech_2026/shi26f_interspeech.html)
