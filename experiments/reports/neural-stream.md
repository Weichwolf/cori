# Sentence streaming and training context

## Playback

With the [selected neural model](neural-timing.md) installed, run

```sh
python cori.py 'Is it ready? Yes, it is.'
python cori.py 'Is it ready? Yes, it is.' -o local/story.wav
printf 'Is it ready? Yes, it is.\n' | python cori.py neural --stream -o local/story.wav
python -m experiments.evaluation.stream_trials local/new-stream-run
```

Text arguments play as audio is generated. Playback runs at normal speed.
With `-o FILE.wav`, the reader renders at synthesis speed and saves a WAV.

The benchmark requires a fresh destination. It sends one prompt, waits for
PCM while stdin remains open, then sends the remaining nine contemporary
texts. It verifies the total sample count against separate sentence renders
and records a WAV and JSON timings.

A newline, whitespace after sentence punctuation or EOF releases a reading.
Common titles such as Dr. stay with the following word. For more than 48
words, the reader prefers the last comma, colon or semicolon within that
limit. Newlines therefore affect phrasing. Each unit gets full acoustic
context within the unit. Future sentences are unavailable. The process
retains the lexicon and both networks. Playback uses `paplay`, `aplay`
or `ffplay`. With `--stream`, redirected stdout receives raw mono
22050 Hz s16le. Use `-o -` to request raw PCM explicitly. A regular
output file gets a WAV header finalized at EOF.

The vocoder keeps 48 frames per block (557 ms). HiFi-GAN discards up to 20
context frames on either side. The [optional Vocos decoder](neural-vocoder-alternatives.md#playback)
uses 32. Only the outer sentence edges fade for 5 ms.
Fixed gain avoids per-block normalization. cuDNN TF32 is disabled during
streaming because different convolution shapes produced deviations up to
493 PCM counts in a pilot.

| RTX 3060, ten prompts, 15 sentences | Repeat run |
|---|---:|
| Process launch to first PCM | 2.77 s |
| Wall time including startup | 5.95 s |
| Audio duration | 50.94 s |
| Median warm sentence to first decoded block | 30 ms |
| Warm processing time / audio time | 0.054 |
| Peak absolute block error in PCM counts | 1.53 |

Warm timing excludes the first sentence, waiting for input, playback and
device buffering. Block error compares the same mel with one uninterrupted
decode before gain rounding and fades. Ordinary batch playback can differ in
phrasing and gain. CPU and CUDA WAV output worked. Physical speaker playback
was untested. A batch video-call control remained byte-identical.

Short fixed tails crowded the sentences together. Streaming now bounds
predicted gaps by the middle half of non-paragraph training gaps per mark,
including the next lead. For example, 2,135 periods gave 780–1240 ms and
218 questions gave 403–860 ms. Longer tails exposed metallic buzzing when
padding was adjacent to silence. Supplying silence as the missing phone
neighbour after duration prediction removed the buzz in the samples heard.
A little hiss and flat questions remain. In a separate batch comparison
the same substitution changed median mel error from 5.59 to 5.60 dB and
pitch from 109.38 to 109.96 cents. Keep it confined to streaming by default.

## CPU and GPU timing with Inverted

Measure the default neural reader on the Intel Core i5-10400 and RTX 3060
in the same host, using four PyTorch CPU threads for both paths. Each
reading uses normal sentence streaming. Warm readings start after the
short first reading in the same Python process, with the vocoder and
text encoder cached. Times exclude audio device buffering.

| Live stream measurement | CPU | RTX 3060 |
|---|---:|---:|
| First PCM after fresh CLI launch | 3.97 s | 4.32 s |
| Wall time for the same 39.10 s stream | 23.00 s | 7.33 s |
| First block on a warm 12.23 s dialogue | 0.377 s | 0.155 s |
| Render time for that dialogue | 5.64 s | 0.78 s |
| Render time for 60.65 s of warm narration | 27.89 s | 2.87 s |

The cold test sends “The sea was quiet.” over an open pipe, waits for PCM,
then sends nine more sentences. The warm dialogue starts “When I got
home, there was a message on my phone.” The input was already available
in both warm tests. Each delivered subsequent blocks before the prior
audio duration was exhausted. These single runs describe this host and
checkpoint. The one-thread lab environment took 9.84 s to emit 5.93 s of
audio in its first in-process stream. Use four threads for CPU playback on
this host if sourcing the lab environment.

To benchmark both devices with the standard prompt panel, run

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python -m experiments.evaluation.stream_trials local/stream-cpu
OMP_NUM_THREADS=4 python -m experiments.evaluation.stream_trials local/stream-cuda
```

## Does joining clauses improve the voice?

Warm-start the contour model with its trained comma predictor retained.
Join only contiguous audio and phone ranges within each recording, stopping
at sentence punctuation. Recording edges and excluded spans can leave
fragments. The 687 validation units stay unchanged. Both runs used AdamW,
seed 322, 2,400 steps, about 43 seconds each and at most 1,575 MiB allocated.

| Training | Units | Final validation mel L1 | Median mel dB | Pitch cents | Word ms median / p90 | Pitch correlation |
|---|---:|---:|---:|---:|---:|---:|
| Starting checkpoint | 21,036 | — | 5.61 | 109.96 | 30 / 90 | .716 |
| Joined | 9,559 | .6797 | 5.66 | 113.19 | 30 / 100 | .709 |
| Separate | 21,036 | .6798 | 5.61 | 111.73 | 30 / 100 | .721 |

All three text-only renders matched 859 words in one joint alignment of 32
chapter 6 development readings. Alignment can shift slightly between runs.
Locked chapters stayed sealed. In level-matched 0080, the joined model
ran through the original breath after “eyes”. “And when very young” sounded
compressed. Neither continuation clearly improved the new phone question
or meeting contrast. Keep the starting checkpoint. These results only test
grouping within the existing architecture. A longer run is unwarranted so far.

```bash
w=local/cori-speech
for name in joined322 split322; do
    flags=()
    if [[ $name == joined322 ]]; then flags+=(--sentences); fi
    python -m training.fit.reading_net "$w" "$w/$name" --seed 322 --steps 2400 \
        --pitch-bins --arch attention --contour --warm "$w/gap-comma/attention.pt" "${flags[@]}"
    python -m experiments.evaluation.modern_readings "$w/new-$name" attention --models "$w/$name"
    python -m experiments.evaluation.reading_trials "$w/$name/attention.pt" "$w/test-$name"
done
python -m experiments.evaluation.reading_alignment "$w/ctx-first" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{joined322,split322,gap-comma}
```
