# Sample envelopes across playback speeds

Start with [Bvoice24](bend-filter.md). A faster sample raises both pitch
and formants. Test how far offline EQ can compensate for that coupling
with the same oscillator, filter patch and number of MIDI zones.

## Inventory fit

Compile 483 Frankenstein inventory passages, collecting 33,969 one-shot
attacks from 2,501 recordings. Integrate the scheduled pitch wheel into
source time. Sample the resulting speed at regular source positions.
Only the inventory texts enter this fit. The independent chapters remain sealed.

* **Single** keeps every address. Fit smooth EQ for each frame of each
  used one-shot over its observed speed distribution. Count two extra
  neutral observations per frame. Project power through 25 mel filter
  banks spanning ±300 cents at 25-cent intervals. Match the blurred,
  mean-centred log spectrum of the original, unbent frame. Minimize
  expected mean squared dB error plus .15 times mean squared gain and
  .20 times mean squared gain differences between adjacent bands.
  Run 32 Adam steps at .65, clipping gains to ±8 dB. Smooth in time,
  normalize frame energy, invert with original phase and fade back at
  the cuts. The RTX 3060 fit reduced surrogate RMS from 1.643 to 1.344
  dB over 97,854 frames before smoothing and repacking.
* **Split** also allocates 171 alternates for 151 recordings. Estimate
  one centroid in each direction against a fixed neutral choice using
  vowel-weighted pitch. Rank offers by expected squared pitch error
  reduction per byte. Replace redundant takes with at most one training
  use each, retaining at least one per sequence. The donors account for
  64 training attacks. Fit EQ separately after partitioning the requests.
  Surrogate RMS fell from 1.648 to 1.328 dB over 101,672 frames.
* **Analytic** uses the same donors. Leave the primary PCM unchanged and
  apply the existing inverse envelope correction to each alternate
  using its mean speed curve weighted by vowel presence.

During compilation, exclude alternates from ordinary selection. After
scheduling MIDI, choose the closest pitch centroid using the actual
wheel curve, keeping the primary on ties or conflicting keys. Change
the key and velocity of Note On and pair the release with the same key.
This adds no messages. All processing at playback uses the existing
one-part renderer. The split bank uses 28,063,728 sample page bytes,
405,504 bytes of catalogue reserve and 1,510,743 bytes of metadata,
or 29,979,975 bytes under the Python accounting model. Hardware fit
remains unverified.

## Development results

Fresh text compilation, standard MIDI serialization, CPU replay and
realignment on 32 chapter 6 passages. The off controls disable address
switching after building the corresponding bank. Replacing donors or
editing primary PCM can affect the planner's own acoustic preview.

| Bank | Median mel dB | Pitch cents | Duration median / p90 ms | Extended / new gaps | Impulse flags / near boundaries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bvoice24 | 7.30 | 136.75 | 30 / 102 | 34 / 6 | 141 / 19 |
| Analytic off | 7.31 | 136.75 | 30 / 100 | 33 / 6 | 148 / 22 |
| Analytic | 7.30 | 138.57 | 30 / 100 | 34 / 6 | 150 / 22 |
| Single | 7.19 | 138.57 | 30 / 110 | 34 / 7 | 153 / 24 |
| Split off | 7.20 | 138.57 | 30 / 110 | 32 / 5 | 148 / 24 |
| Split | 7.18 | 138.57 | 30 / 110 | 32 / 5 | 148 / 24 |

Separate the waveform effect from timing changes by keeping the
control word and phone boundaries fixed. For Single, replay Bvoice24
MIDI unchanged. For the other two, verify that decoding both scores
yields identical performances after mapping alternate files to their
primaries. Changes below are means over 859 words. Intervals are
descriptive 95% passage bootstrap intervals for the equally weighted
passage mean, using 5,000 draws from a single development chapter.

| Intervention | Switches / notes | Word change dB | Passages improved | Passage mean dB and interval |
| --- | ---: | ---: | ---: | ---: |
| Single PCM | 0 / 2607 | −.0954 | 32 | −.0941 [−.1057, −.0830] |
| Analytic routing | 157 / 2604 | −.0191 | 28 | −.0209 [−.0279, −.0142] |
| Split routing | 155 / 2605 | −.0177 | 28 | −.0190 [−.0255, −.0130] |

Single improves 347 of 564 aligned vowel centres, averaging −.127 dB.
Analytic improves 24 of 36 centres inside switched attacks (−.449 dB).
Split improves 26 of 38 such centres (−.267 dB). These subsets differ.
Most of the measurable benefit comes from preparing the primary recordings.

In direct A/B listening, the small spectral changes were hard to pick
out. In 06-0037 the delivery of “so much grace” still breaks into
separate stresses. In 06-0014 “at length” still jumps out and the
phrase runs together afterwards. In 06-0091 the pause after “kite”
sounds abrupt and the pitch of “with” is particularly far off.
New prose about a parcel arriving on Thursday morning has a recognizable
voice but uneven vowel lengths and a mechanical cadence. Split melody
spread is 157 cents against 242 in the reference. Keep Bvoice24 as
the comparator and retain the GPU fits for further work on phrasing.
The impulse detector flags possible defects and cannot establish audibility.

## Replay and streaming

The 32-way hybrid renderer with CPU recursive filtering matched all
12,600,480 Split CPU frames exactly. There were no early one-shot
releases or simulated DIN attack delays. During concurrent fitting
the first Split stream block missed the 450 ms deadline by 120 ms.
Warm the pitch contour cache before accepting input. In separate runs
without training, Split startup took 4.024 s with 63 ms minimum
delivery margin and Single took 3.945 s with 60 ms margin. Both
streams replayed identically, including across cache settings. Load
and caching changed together, so concurrent timing remains unqualified.

## Reproduction

Use a fresh local workspace with the inventory corpus, Bvoice24,
MFA environment and the Bash function `evaluate_rhythm` from
[word timing](rhythm.md). Use the same five worker partition for
byte reproducibility. A second Split build matched byte for byte.

```bash
. local/env.sh
w=$PWD/local/cori-speech
s=sounds/speech
for pair in 'analytic shade1' 'single warpsingle' 'split warpsplit'; do
    read -r mode name <<< "$pair"
    python "$s/fit_bend_variants.py" "$w/four-books" "$w/bvoice24" "$w/$name" --mode "$mode" --jobs 5
done
python - "$w" <<'PY'
import json, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, control in [('shade1', 'shadeoff'), ('warpsplit', 'warpoff')]:
    path = shutil.copytree(root/name, root/control)/'phrase-model.json'
    model = json.loads(path.read_bytes())
    model['bend_variants']['enabled'] = False
    path.write_text(json.dumps(model, ensure_ascii=False, separators=(',', ':')))
PY
evaluate_rhythm 32 wide bvoice24 shadeoff shade1 warpsingle warpoff warpsplit
for pair in 'shadeoff shade1' 'warpoff warpsplit'; do
    read -r control name <<< "$pair"
    a=$w/$control-wide
    b=$w/$name-wide
    python "$s/compare_book.py" "$b/clips" "$a/audit/grids" "$b/fixed"
    python "$s/measure_bend_variants.py" "$w/$name" "$a" "$b"
done
python tools/check_bank.py "$w/warpsplit"
python tools/benchmark_synth.py "$w/warpsplit" "$w/warpsplit-wide"/*.mid
python "$s/check_stream.py" "$w/warpsplit" "$w/warpsplit-stream" --long-first --prose
```

For the fixed Single comparison run the following from the repository root.

```bash
base=$w/bvoice24-wide
v=$w/staticwarp
mkdir -p "$v/clips"
PYTHONPATH="$s" python - <<'PY'
import json
from pathlib import Path
from speech import direct_render,PRELUDE
from midi_speech import performance
w=Path("local/cori-speech")
bank=w/"warpsingle"
data=json.loads((bank/"bank.json").read_bytes())
for path in sorted((w/"bvoice24-wide").glob("*.mid")):
    direct_render(bank,performance(path,data,PRELUDE),w/"staticwarp/clips"/(path.stem+"--python.wav"),-1)
PY
cp "$base"/*.mid "$v"
cp "$base"/clips/*--original.wav "$v/clips"
python "$s/compare_book.py" "$v/clips" "$base/audit/grids" "$v/fixed" >local/staticwarp-fixed.log
python "$s/measure_bend_variants.py" "$w/warpsingle" "$base" "$v"
```
