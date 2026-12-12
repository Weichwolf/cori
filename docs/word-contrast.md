# Word contrast in joint search

Start with [rounded](labial.md). Repeat the [audio search](voice-search.md)
with 28 candidates including the incumbent, eight elites and eight
generations. Use seed 611, 12 inventory clips for fitting and ten from
other chapters for selection. Score 30 more inventory clips after
recompilation. Earlier training and sample selection used these books.
The independent chapters remain sealed.

## Experiment

Optimize four PCM band gains in each of three groups. Give priority
to units containing fricatives or affricates. Next select units with
vowels and pool the rest. Keep the existing protected endpoints, loops,
breaths and headroom limits. Include BP12 cutoff and resonance and
scale CC53 and CC2. Each candidate renders a batch of readings. The
oscillator and spectral analysis use CUDA, the recursive filter and
gain stage use the CPU. Candidates share the initial note sequence
during training. After export, new PCM can affect the compiler's own
preview and the notes selected for held vowels.

Let B be the previous multiresolution Mel and level objective. Take
12 probes per matched word. Use a 25 ms window for frame-centred
log-Mel bands and 40 ms for passage-centred level. Compute mean
absolute differences for the following features.

* S compares the sorted probes of each band within a word. Equal
  sample counts make this a one-dimensional Wasserstein distance.
* M compares signed two-step changes of band levels after averaging
  adjacent probes.
* L compares sorted level probes within the word.
* E compares signed two-step level changes.

Timbre28 uses 0.40 B + 0.36 S + 0.09 M + 0.09 L + 0.06 E. Mel28
uses only B, with the same parameter space and initial population.
These weights are experimental. The objective has no explicit penalty
for pitch, repeated waveforms or impulses.

Generation seven first reached the winning Timbre28 selection score
of 5.31047 from 5.33051. It selected BP12 94/14, CC53 depth 13 and
CC2 contrast 159%. Generation three won for Mel28 at 6.92623 from
6.94871 with BP12 105/31, depth 2 and contrast 141%. Compare both
using the same combined loss after recompiled MIDI, CPU playback and
new forced alignments.

| Voice | Fit | Selection | Other 30 | Other M | Other L |
|---|---:|---:|---:|---:|---:|
| Rounded | 5.48903 | 5.33051 | 5.35324 | 5.86780 | 3.65454 |
| Mel28 | 5.47464 | 5.30805 | 5.33469 | 5.87352 | 3.54564 |
| Timbre28 | 5.47060 | 5.32030 | 5.33061 | 5.87721 | 3.53562 |

Both chiefly improve levels. Spectral movement worsens slightly.
The small difference on the other 30 does not establish a reliable
advantage for the new loss. Nine held notes changed sample in the
32 development passages with Timbre28. One /ʊ/ hold disappeared
from “childhood” in 06-0055.

## Development and listening

Expression28 isolates Timbre28's CC2 scaling with the base PCM,
filter and CC53. Measure the 32 text-only passages in chapter 6.

| Voice | Mel dB | Body level error dB | New / extended gaps | Weak joins | Impulse flags / near boundary |
|---|---:|---:|---:|---:|---:|
| Rounded | 7.29 | 2.22 | 6 / 34 | 20 | 146 / 21 |
| Mel28 | 7.29 | 2.11 | 5 / 32 | 18 | 155 / 23 |
| Timbre28 | 7.32 | 2.12 | 6 / 34 | 23 | 151 / 22 |
| Expression28 | 7.29 | 2.14 | 6 / 32 | 20 | 153 / 23 |

Median pitch and duration errors remain 138.57 cents and 30 ms.
The channel messages of Expression28 differ only in 19,793 CC2
values. Reuse the rounded word boundaries for a second comparison.
Across 859 words, mean absolute body level error falls by 0.195 dB.
Giving passages equal weight, 26 of 32 improve, with mean change
−0.193 dB. A descriptive 95% bootstrap interval from 5,000 resamples
of these passages is −0.264 to −0.125 dB. These passages come from
a single chapter. The onset interval includes zero. Timing is fixed,
so the change in gap counts after realignment is not evidence that
the controller repaired pauses.

On 557 matched words at least 140 ms long, median 10–30 Hz envelope
modulation in the 90–900 Hz band rises from 1.70 to 1.75 dB against
2.13 recorded. Median paired absolute error remains 1.40 dB.
Listen to 06-0047 “could” and 06-0091 “from”. Body level error
improves by 2.57 dB on the former and worsens by 2.23 on the latter.
“From” stands out too strongly. The emphasis change is subtle in
06-0034. The end of “constraint and caprice” still sounds rushed.
On reviewing the new Expression28 flags at 7.072 s in 06-0046,
2.776 s in 06-0059 and 5.930 s in 06-0099, I hear hard consonant
edges but cannot confidently identify distinct new clicks.

Keep rounded as the general baseline and Expression28 for dynamics
comparisons. Discard the two joint trial banks. Expression28 uses
29,998,864 bytes including reserves. All 2,880 addresses passed bank
replay. Hybrid playback matched 12,585,314 CPU frames. Streaming
gave identical MIDI and 83 ms minimum headroom after startup.

## Reproduction

Use fresh paths with the environment from [pause placement](pause-placement.md),
calibrate_search from [audio search](voice-search.md), and
evaluate_rhythm from [rhythm](rhythm.md).

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
calibrate_search rounded
for name in timbre28 mel28; do
    options=()
    if [ "$name" = mel28 ]; then options+=(--spectral-only); fi
    cmd=(python "$s/voice_search.py" "$w/rounded" "$w/$name.json")
    "${cmd[@]}" --fit "$w/rounded-fit" --seed 611 --iterations 8 --size 28 --articulation "${options[@]}"
    "${cmd[@]}" --export "$w/$name"
    calibrate_search "$name"
done
for name in rounded timbre28 mel28; do
    python "$s/voice_search.py" "$w/$name" "$w/timbre28.json" --replay "$w/$name-fit"
done
python - "$w" <<'PYTHON'
import json,sys
from pathlib import Path
w = Path(sys.argv[1])
data = json.loads((w/"timbre28.json").read_bytes())
data["params"][-2] = 8
with (w/"expression28.json").open("x") as stream:
    json.dump(data,stream)
PYTHON
python "$s/voice_search.py" "$w/rounded" "$w/expression28.json" --export "$w/expression28" --parts midi
evaluate_rhythm 32 wide timbre28 mel28 expression28
b="$w/rounded-wide"
d="$w/expression28-wide"
python "$s/compare_book.py" "$d/clips" "$b/audit/grids" "$d/fixed"
python "$s/measure_cc2.py" "$b" "$d" 159
for run in "$b" "$d"; do
    mkdir "$run/mod"
    ln -s ../clips "$run/mod/clips"
done
ln -s ../audit/result "$b/mod/result"
ln -s ../fixed "$d/mod/result"
python "$s/measure_modulation.py" --run "$b/mod" --run "$d/mod"
python tools/check_bank.py "$w/expression28"
python tools/benchmark_synth.py "$w/expression28" "$d"/*.mid
python "$s/check_stream.py" "$w/expression28" "$w/expression28-stream" --long-first --prose
```
