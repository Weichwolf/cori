# Spectral envelope training on vowels

The [previous correction](neural-spectral-clock.md) changes the mel
output over active speech. Restrict the target to vowels and test a loss
that rewards placing spectral energy at the right frequencies within each
band. The model still receives its original text-derived acoustic inputs.

## Fit and seed selection

Use the 512 fitting and 128 selection passages on the frozen predicted
phone clock. Match complete word pronunciations, then keep vowels with
voicing in the prediction and reference at the nominal phone phase.
Reference log mel peak must exceed −5. Keep five nearby mel frames
clipped to the same reference phone. This leaves 110,270 fitting and
28,119 selection frames. The reader has previously seen the inventory.

Use the same width-96 bounded residual for all arms, with a limit of
.85 natural-log units before nine-band smoothing. Predict the correction
from the frozen decoder's normalized hidden state. All arms match the
smoothed, level-adjusted log mel spectra, using the earlier soft
within-phone alignment. Train with a penalty on the absolute level error
and on departure from the original prediction, with extra weight outside
the vowel support. The latter constrains changes to consonants and gaps
during fitting. The playback model applies its predicted correction
without access to the training mask.

| Arm | Additional loss |
| --- | --- |
| Envelope | — |
| Transport | .24 times the difference in cumulative spectral energy across three normalized bands |
| Wave | Transport plus .35 times the same losses through waveform generation for one passage every fourth step |

Use bands split at about 150, 745, 1,660 and 2,630 Hz. Normalize the
squared magnitude from the smoothed log-mel representation within each
band and sum the absolute differences of the cumulative distributions.
This distance has units of mel bins. It measures the movement of energy
within each band, including formant regions, without estimating individual
formant tracks. The waveform arm uses the real Vocos waveform and the
same loss after mel reanalysis. Training uses matched seeds 863 and 864,
500 AdamW updates, four passages per update and learning rate .0006.
The common inner criterion weights envelope error, transport distance,
level error and departure at 1, .15, .10 and .15. The six fits selected
step 500. Per-arm seed selection chose 863 before accessing the reserved
audio. The fits took 4.62–6.82 s per seed on the RTX 3060 with
up to 1,264 MiB allocated, excluding cache preparation.
In a replay from the same feature cache, Envelope and Transport match
the table at its displayed precision. Wave 863 still selects step 500,
and Wave 864 selects step 250. The replayed Wave weights differ from
the original GPU fits. The audio tables use the original checkpoints.

| Selected fit | Inner envelope error | Inner distance in mel bins | Inner level error |
| --- | ---: | ---: | ---: |
| Base | .31134 | .97718 | .32509 |
| Envelope | .30767 | .97050 | .32446 |
| Transport | .30771 | .96342 | .32506 |
| Wave | .30849 | .96648 | .32554 |

## Text-only evaluation

Compare Vocos with the base reader, the [Intervals pitch candidate](neural-book-balance.md),
and the three fitted residuals on top of Intervals. The four pitch-matched
readers give byte-identical phone frames and level envelopes. Freeze
all 80 WAVs and controls on [16 new paragraphs from The Scarlet Letter](../protocols/scarlet-letter-vowel-envelope.json)
before downloading archive sections 10 and 23. Never use these paragraphs
for fitting. They share no twelve consecutive words with the four-book
or Secret Agent inventory. Render the [four modern prompts](../protocols/modern-vowel-envelope.json)
without a reference score. For the four-book comparison regenerate two
passages from each earlier baseline byte for byte and reuse the earlier
frozen baseline WAVs for the full 64-passage panel.

All 16 new paragraphs aligned, giving 919 words and 5,558 shared voiced
points. The waveform vowel diagnostic retains 416 vowels of at least
35 ms on each clock from words with identical phone sequences. Measure
the original and synthesized envelopes at 30%, 50% and 70% of each vowel
using 22.05 kHz audio on each side's own clock. The table reports pooled
medians. The strongly harmonic diagnostic shares 2,116 points.

| Reader | Word mel dB | Voiced F0 error cents | Vowel envelope dB | Vowel transport | Absolute HNR error dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 5.646 | 113.19 | 3.059 | .967 | 3.537 |
| Pitch | 5.644 | 107.57 | 3.065 | .956 | 3.634 |
| Envelope | 5.651 | 107.57 | 3.071 | .969 | 3.635 |
| Transport | 5.648 | 107.57 | 3.084 | .953 | 3.656 |
| Wave | 5.654 | 108.24 | 3.071 | .969 | 3.671 |

Relative to Pitch, the mean paired passage vowel envelope error increases
by .033, .026 and .031 dB. The descriptive interval over passage resamples
for Wave is [+.017, +.044] dB. Transport changes its target waveform metric
by −.003 mel bins [−.011, +.004]. The pitch and whole-word spectra are
close across the three corrections. Median word-duration error stays at
24.06 ms. The improvements on matched training-clock targets do not
transfer to a convincing vowel or harmonicity advantage on new readings.

On the earlier 64 passages and 1,869 words, median word mel distance is
5.313 / 5.331 / 5.329 / 5.319 / 5.318 dB in table order. Paired mean
passage errors improve by .011–.018 dB for the three corrections over
Pitch. Median absolute HNR error on 4,579 shared points is 3.557 / 3.555 /
3.579 / 3.620 / 3.559 dB respectively. The added residuals remain
research comparisons.

The level-matched comparisons for 623-028 and 623-014 cover Wave's
smallest and largest paired passage vowel-envelope errors relative to
Pitch. The local modern prompts also have anonymous pairs. The Wave reader
produced 4.41 seconds of standalone 22.05 kHz mono WAV on CPU. Both direct
audio delivery and a synthetic video audio probe omitted audio in this
session. Listening qualification remains open.

## Reproduction

Use the [lab environment](../../docs/control-lab.md) and pinned Vocos assets. The
first three freeze commands use only inventory text. Use fresh folders.

```bash
. local/env.sh
r=local/vowel-envelope
sources=local/cori-speech/catalog-92/sources
b="$sources/scarlet-letter-v2"
pitch="$sources/secret-agent-v2/word-balance/intervals/ordinary.pt"
p=experiments/protocols/scarlet-letter-vowel-envelope.json
mkdir -p "$r/controls"
for i in 0 1 2; do python -m experiments.neural.retime_freeze "$r/controls/x$i.pt" "$i"; done
python -m experiments.neural.vowel_envelope prepare "$r/controls" "$r/inventory.pt"
python -m experiments.neural.vowel_envelope fit "$r/inventory.pt" "$r/fit"
python -m experiments.neural.vowel_envelope select "$r/fit" "$r/play" --pitch "$pitch"

models=(--model base local/cori-speech/neural/neural.pt --model pitch "$pitch")
for m in envelope transport wave; do models+=(--model "$m" "$r/play/$m/attention.pt"); done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" --edition scarlet-letter --protocol "$p" "${models[@]}"
python -m training.corpus.fetch_catalogue_book scarlet-letter "$b" --development 10 23
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" \
    --edition scarlet-letter --protocol "$p" --harmonics --whisper-model "$asr/small-en"
python -m experiments.evaluation.vowel_envelope_score "$r"

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python cori.py attention --vocoder vocos \
    --models "$r/play/wave" 'The blue route goes through the old town.' -o "$r/cpu.wav"
```

For the four-book panel stream the same checkpoints through
`tools.turn_playback.streamed` with `tools.cadence_data.sample(False)` and
`state["vocoder"] = "vocos"`, then run `experiments/evaluation/rhythm_metrics.py` and
`experiments/evaluation/repeat_harmonics.py`. Render the four modern texts from the prompt
manifest through the same streamer. The reader CLI plays live by default.
