# Timing before commas

Start from [UpReach4](pitch-reach.md). Keep the sample bank, patch and
pause predictor. Adjust the last word before a printed comma that starts
a new clause. Skip inferred breaks, linked commas and cases where the
next word is unknown. Use the same one-word lookahead as pause prediction.

## Inventory evidence

Collect 2,768 boundaries from the Frankenstein inventory chapters.
Require known pronunciations, matching text and alignment tokens, and
a matching final clause after the planner's internal break decisions.
Use the original word duration and following silence from the inventory
alignment. Compare the word to both the text request and the span between
the selected word cuts before wheel timing. The latter includes the
first pass of vowel insertion. No development speech enters fitting.

Fit robust ridge regressions to timing residuals using clause length,
pronunciation, requested phone lengths, lexical classes of the last
and following word, and the existing pause prediction. Run twelve
reweighted solves with a 60 ms Huber threshold and coefficients rounded
to tenths of a millisecond. Hold out each chapter number modulo five
for this diagnostic. The existing voice was built from the full inventory.

| Target | Initial mean absolute error in ms | After regression in ms |
| --- | ---: | ---: |
| Text duration | 68.22 | 58.41 |
| Selected source duration | 92.44 | 66.62 |
| Silence | 135.45 | 136.12 |

Median signed errors before correction are −26.47, −66 and −2 ms.
Source and gap errors correlate at 0.10. Short words do not consistently
imply overlong pauses. Discard the gap regression. Use the other two to
adjust requested phone durations before selection. Bound the adjustment
to −35 through +105 ms and −15 through +36 percent, applying the tighter
limit. The source correction is a feed-forward estimate. Selection can
change after the estimate. A fresh fit produced byte-identical weights.

## Experiments

Btime0 uses the text residual and Btime1 uses the source residual.
Bopen0 and Bopen1 also try the existing vowel split search inside
the final word when the requested segment exceeds its recorded span
by more than 42 ms. This allows a short internal vowel to receive a
dedicated MIDI sustain. Hard20 and Hard55 use Bopen0 with a 20 or 55 ms
budget for repeated source samples before Note Off. Limit both the
initial gate and the later whole-period recovery. An initial test that
limited only the first gate was superseded because recovery added time
back. The cap is on the planning clock. Wheel timing and final phase
alignment can change the realized gate.

Use 32 chapter 6 development texts and the same reference grid for
every comparison. Reuse the first generated grid per identical waveform.
54 printed comma boundaries remain across 28 passages after grouping.
The following columns give mean absolute errors in ms. Combined measures
word plus gap. Arrival measures the next word onset relative to the first
word of the passage. The interval resamples whole passages 5,000 times
and describes the change in word error from UpReach4 on this chapter.

| Model | Word | Gap | Combined | Arrival | Word change interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| UpReach4 | 81.85 | 95.93 | 124.44 | 291.48 | |
| Btime0 | 76.11 | 96.48 | 124.44 | 278.89 | −11.58 to +0.40 |
| Btime1 | 79.07 | 98.15 | 126.11 | 262.96 | −11.64 to +6.30 |
| Bopen0 | 61.85 | 95.00 | 114.26 | 245.19 | −30.67 to −8.15 |
| Bopen1 | 64.81 | 99.07 | 117.22 | 224.63 | −30.16 to −2.45 |
| Hard20 | 70.00 | 94.63 | 119.44 | 270.19 | −19.65 to −2.67 |
| Hard55 | 64.44 | 96.30 | 118.15 | 254.44 | −26.83 to −7.14 |

Across 859 words the median duration error stays at 30 ms. The first
two columns below use the shared reference analysis. The final columns
use each playback's joint report. The repeat fraction counts time beyond
the loop end as a fraction of held gate time across all sustained notes.
Flags are possible impulses, which require listening.

| Model | Mel dB | Pitch cents | Repeat fraction | Weak joins | Flags | New gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UpReach4 | 7.20 | 134.97 | .2207 | 29/907 | 147 | 6 |
| Btime0 | 7.18 | 134.27 | .2299 | 34/908 | 149 | 5 |
| Btime1 | 7.18 | 134.27 | .2544 | 31/908 | 148 | 6 |
| Bopen0 | 7.21 | 134.27 | .2421 | 35/920 | 151 | 5 |
| Bopen1 | 7.20 | 134.27 | .2701 | 33/920 | 149 | 5 |
| Hard20 | 7.15 | 134.27 | .2047 | 29/921 | 154 | 6 |
| Hard55 | 7.17 | 134.27 | .2294 | 32/919 | 154 | 5 |

Across 42 budgeted notes, Hard20 and Hard55 replay 627 and 1,358 ms
of repeated audio before release. The longest individual repetitions
are 22.59 and 63.65 ms. Integrating the serialized wheel gives source
overruns of up to 2.79 and 1.17 ms respectively. Keep Hard20 as a
candidate for reduced repetition, Hard55 for timing, and Bopen0 as
the uncapped control.

## Listening and verification

In 06-0006 “This man” originally sounds like a swallowed syllable.
Hard20 lengthens “man” from 190 to 330 ms, Hard55 to 370 ms and
Bopen0 to 420 ms against 430 ms recorded. I hear a clearer vowel
in all three. In 06-0046 the longer sustained “young” sounds static,
especially without the cap. In 06-0091 “kite” reaches 440 ms with
both caps against 570 ms recorded. Its following gap remains 300 ms
against 150 ms. In 06-0036 “fatigue” ends abruptly and Hard20 increases
its absolute duration error by 70 ms. New prose about a train and a
list of clothes still has a mechanical rhythm and distinct breaks.

The stream checker now consumes all clauses emitted for each submitted
sentence. The four new comma prompts add nine blocks to the existing
21. Hard20 and Hard55 start in 4.37 and 4.42 seconds with minimum
delivery margins of 24 and 21 ms. Both stream replays match their MIDI
files sample for sample. Hard20 uses 29,980,610 bytes in the Python bank
audit. Its hybrid renderer matches 12,644,658 CPU frames. No simulated
wire delay or premature one-shot release was found. The independent
readings remain sealed.

## Reproduction

Load the local environment and the Bash function evaluate_rhythm from
[word timing](rhythm.md). Use fresh output directories.

```bash
w="$PWD/local/cori-speech"
s=sounds/speech
python "$s/boundary_time.py" "$w/four-books" "$w/upreach4" "$w/boundary-fit.json" --jobs 5
python - "$w" <<'PY'
from pathlib import Path
import json, shutil, sys
w = Path(sys.argv[1])
for name in ("btime0","btime1","bopen0","bopen1","hard20","hard55"):
    path = shutil.copytree(w/"upreach4",w/name)/"phrase-model.json"
    model = json.loads(path.read_bytes())
    model.update(json.loads((w/"boundary-fit.json").read_bytes()))
    timing = model["boundary_time"]
    timing["source_share"] = float(name.endswith("1"))
    if not name.startswith("btime"):
        timing["open_ms"] = 42
    if name.startswith("hard"):
        timing["repeat_ms"] = int(name[4:])
    path.write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
PY
names=(upreach4 btime0 btime1 bopen0 bopen1 hard20 hard55)
evaluate_rhythm 32 wide "${names[@]}"
runs=()
for name in "${names[@]}"; do runs+=("$w/$name-wide"); done
python "$s/measure_boundary_time.py" "$w/upreach4" "${runs[@]}"
for name in hard20 hard55; do
    python tools/check_bank.py "$w/$name"
    python "$s/check_stream.py" "$w/$name" "$w/$name-comma-stream" --long-first --prose --commas
    python tools/benchmark_synth.py "$w/$name" "$w/$name-wide"/*.mid
done
```
