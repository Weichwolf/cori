# Pause placement and delivery rate

Start with the corrected [measured voice](vowel-register.md). This
experiment changes text planning. Every variant keeps the original
PCM and patch. Use the same 32 chapter 6 development texts and never
pass a recording to the text compiler.

## Observations

Five of eight new gaps over 35 ms occur at printed commas, one after
an inferred break and two within phrases. At 14 of 748 unpunctuated
word boundaries the recording pauses for at least 120 ms while replay
leaves at most 35 ms. The final column of the
table below counts *all* such misses including punctuation.

* Asides restores the comma grouping experiment from the earlier
  compiler. Inventory timing attaches “and”, “but” and “oh” forward
  as single-word introductions. Attach a comma-delimited “however”,
  “indeed”, “perhaps”, “sir”, “therefore” or “too” to the preceding
  phrase. Holding out one inventory track at a time, 155 of 161
  predicted attachments out of 781 insertions had gaps below 100 ms.
* Breaths refits the comma gap regression after grouping, with 12,416
  comma examples across the books. In five chapter folds, mean error
  on 4,714 Frankenstein inventory commas falls from 135.72 to 134.12 ms.
  Grouping was fitted before this diagnostic.
* Bridges and elastic use a new CUDA pause classifier. Learn from
  19,300 inventory clauses in four readings, with at least two words
  on each side of 113,052 possible splits. The target is a gap of
  at least 120 ms. The 154 inputs combine the earlier dependency,
  elapsed time and lexical features with balance relative to other
  splits and three indicators for the other books. Use the Frankenstein
  setting for new text.
* Fit 14 tanh units and one logit with binary cross entropy, CUDA AdamW,
  seed 719, learning rate 0.007, weight decay 0.05 and batches of 1,024.
  Hold out chapters divisible by five. Epoch 25 of 28 minimizes the
  quantized loss on the Frankenstein subset at 0.03718. With that
  epoch fixed, five chapter folds give 95 correct positions out of
  203 choices at threshold 0.3 and 47 of 84 at 0.5 across 7,119
  Frankenstein clauses. Epoch selection used one of those folds.
  Refit on all inventory chapters. Int8 weights use a scale per tensor
  and lossless compression where useful. Two fresh feature extractions
  and GPU fits gave identical serialized networks.
* Bridges replaces the old internal break decision with one 150 ms
  pause at the highest probability of at least 0.3 per clause.
  Elastic keeps the old decisions. It distributes 350 ms times the
  sum of internal probabilities as extra planned phone duration,
  with 75% concentrated near the possible breaks. Cap each word at
  16% extra. This changes MIDI selection, holds and wheel timing.
* Leisure instead calibrates the global phone clock using 52 inventory
  readings and their corrected MIDI replay. Take the median ratio of
  summed aligned word durations in each reading, excluding pauses.
  The result is 1.0573. Poise combines elastic with half the logarithmic
  rate correction, a factor of 1.0283.

## Development

Use the first run's reference alignment throughout the timing comparison.
Arrival is mean absolute error in milliseconds relative to the first
word onset per passage. Comma is gap MAE at all 58 printed commas,
including those merged by the planner. New counts gaps above 35 ms
where the reference is at most 35 ms. Other acoustic measures use
each run's own alignment. Median word duration error is 30 ms throughout.

| Voice | Arrival | Comma | Mel dB | F0 cents | Weak joins | Gate repeat | New | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Measured | 297.6 | 109.31 | 7.34 | 138.57 | 28/872 | 21.0% | 8 | 15 |
| Asides | 303.5 | 93.28 | 7.31 | 140.45 | 27/875 | 21.0% | 6 | 15 |
| Bridges | 300.6 | 92.24 | 7.34 | 140.45 | 28/876 | 21.1% | 9 | 14 |
| Breaths | 305.4 | 93.97 | 7.32 | 140.45 | 28/875 | 21.0% | 6 | 15 |
| Elastic | 293.0 | 92.76 | 7.31 | 138.57 | 20/877 | 22.0% | 6 | 15 |
| Leisure | 252.8 | 92.07 | 7.32 | 140.45 | 20/896 | 26.6% | 5 | 15 |
| Poise | 263.6 | 93.79 | 7.34 | 140.45 | 22/889 | 24.5% | 5 | 15 |

I hear a more continuous “debts, therefore” in 06-0007 and “Elizabeth,
therefore” in 06-0073. The first gap falls from 260 to 0 ms, matching
the original. “And, bounding” in 06-0062 is less detached. Bridges
interrupts “more grace than” in 06-0034. All the main candidates still
pause after “country” in 06-0006, several words after the recorded break
after “oblivion”. The unexpected break after “my dear Victor” remains.
Earlier inventory measurements found considerable variation at similar
addresses, so there is no special case for this line.

On the new text “The letter, however, was still lying on the table.
We hurried through the quiet streets towards the station before the
last train could leave.” I prefer attaching “however”. “Quiet streets”
is still indistinct. Leisure sounds more drawn out on sustained vowels.
Keep elastic for further experiments and leisure as a timing comparison.
Poise improves arrival timing over elastic with more repeated gate
content. The table reports repeated time as a fraction of held gate
time. It does not count audible artifacts.

On the overlapping 12 passages elastic gives 7.25 dB, 128.30 cents
and 30 ms, leisure 7.22 dB, 134.97 cents and 30 ms. Each has three
new gaps. All 2,880 sample addresses passed replay. Hybrid playback
matched all 5,026,349 CPU frames for elastic and 5,118,722 for leisure.
The original uncompressed elastic network brought the estimate to
29,999,982 bytes. Compression brings it to 29,999,291 bytes. All 32
MIDI files and CPU renders matched byte for byte with the compressed
weights. Leisure uses 29,996,586 bytes. The 21-block streaming test
gave elastic 72 ms minimum headroom. Under concurrent training leisure
missed its first deadline by 57 ms. Retesting alone gave 79 ms headroom
with an identical MIDI file. Startup precedes this timing measurement.
Independent passages and hardware qualification remain open.

## Reproduction

Use the environment, variation and evaluate_rhythm functions from the
vowel register experiment. Keep the corrected level-fit calibration
and measured bank. Use fresh output paths, including a fresh matrix
after changing alignments. The matrix checks the manifest, parser and
worker count. The default four workers define training order.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
c="$w/four-books"
cp -r "$w/measured" "$w/asides"
python "$s/comma_timing.py" "$c" "$w/measured" "$w/asides-model.json"
cp "$w/asides-model.json" "$w/asides/phrase-model.json"
cp -r "$w/asides" "$w/breaths"
python "$s/comma_fit.py" "$c" "$w/asides" "$w/breaths-model.json"
cp "$w/breaths-model.json" "$w/breaths/phrase-model.json"
python "$s/break_net.py" "$c" "$w/asides/english.udpipe" "$w/break-verified.npz" "$w/break-final.json"
pause_voice() {
    params=$(python - "$w/break-final.json" "$2" "$3" <<'PY'
import json,sys
model = json.load(open(sys.argv[1]))
model.update(json.loads(sys.argv[3]))
print(json.dumps({sys.argv[2]:model}))
PY
)
    variation asides "$1" "$params"
}
pause_voice elastic breath_choice '{"focus":0.75}'
pause_voice bridges breath_group '{"threshold":0.3,"pause_ms":150}'
rate_voice() {
    cp -r "$w/$1" "$w/$2"
    python "$s/reading_rate.py" "$w/level-fit" "$w/$1" "$w/$2-model.json" --strength "$3"
    cp "$w/$2-model.json" "$w/$2/phrase-model.json"
}
rate_voice asides leisure 1
rate_voice elastic poise 0.5
names=(measured asides bridges breaths elastic leisure poise)
evaluate_rhythm 32 wide "${names[@]}"
evaluate_rhythm 12 dev measured asides elastic leisure poise
runs=()
for name in "${names[@]}"; do runs+=("$w/$name-wide"); done
python "$s/measure_phrasing.py" "${runs[@]}"
for name in elastic leisure; do
    python tools/check_bank.py "$w/$name"
    python tools/benchmark_synth.py "$w/$name" "$w/$name-dev"/*.mid
    python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
done
```

## Long introductions before a personal subject

Start with [Bvoice24](bend-filter.md). The pause network's four book
settings all rank “country” above “oblivion” in 06-0006. They give
0.40–0.49 before “he conducted” in 06-0020 and just 0.07–0.13 before
“I include” in 06-0053. Changing the book setting alone appears unlikely
to find these breaks reliably.

Test an optional fallback when the original planner chooses no break.
Look for an initial preposition, optionally after a coordinator, followed
by a long noun group and then a personal pronoun tagged as a subject.
Require 1.4 estimated seconds on the left excluding the coordinator and
0.85 on the right. Exclude earlier verbs, auxiliaries and common relative
and subordinate markers. Reject a second subject or expletive after the
pronoun's governor. Use a planning comma to restart the phrase model
and encode the resulting timing, articulation and melody in MIDI. The
bank PCM and playback patch stay fixed.

The inventory diagnostic counts aligned pairs matching the rule before
checking for an existing cut. These are exploratory counts. The two
development misses motivated the rule and the inventory informed its
thresholds. The 0/120/250 columns give gap MAE in ms for constant delays,
excluding changes in articulation and alignment.

| Book | Candidates | ≥120 ms | ≤35 ms | Median ms | 0 | 120 | 250 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frankenstein | 8 | 3 | 3 | 40 | 198.8 | 193.8 | 226.2 |
| War of the Worlds | 9 | 7 | 2 | 210 | 218.9 | 145.6 | 117.8 |
| Black Beauty | 9 | 8 | 1 | 310 | 264.4 | 164.4 | 96.7 |

No examples qualified in A Guide to Men. The second-subject guard
removed three long gaps from Black Beauty. On the fresh prompt
“In the yellow letter from London I read yesterday there was a small
surprise” it prevents a false pause before “I”. The original planner
still splits “In the last chapter of the novel I finished yesterday the
travellers return to Naples” before “I”.

### CPU playback from serialized MIDI

Only two of 32 development scores changed. Use Bvoice24's reference
timings for arrivals and gaps. Count a miss where Cori pauses for at
least 120 ms and the aligned replay has at most 35 ms. Use fresh
alignments for the duration percentiles.

| Run | Arrival MAE ms | Gap MAE ms | Misses | New | Duration p90 ms | Weak joins |
|---|---:|---:|---:|---:|---:|---:|
| Bvoice24 | 295.2 | 16.71 | 15 | 6 | 102 | 24 |
| Intro120 | 291.3 | 16.36 | 13 | 6 | 110 | 25 |
| Intro250 | 287.7 | 16.02 | 13 | 6 | 110 | 26 |

Median errors remained 7.30 dB, 136.75 cents and 30 ms. Intro250
increased impulse flags from 141 to 142 with 19 near boundaries in both.
After “his friend” I hear a clearer restart on “he conducted” with
Intro250 (260 ms vs 290 recorded). “Domestic circle” now has a distinct
ending before “I include” (250 ms in both). The vowel in “circle” still
sounds uneven. On “After a long walk in the rain she sat down by the
fire” both versions separate “rain” from “she” clearly. “Fire” sounds
strained. The missing pause after “seek him out” remains.

Keep Intro250 as an optional timing comparison. The inventory evidence
for Frankenstein is weak and the two examples cannot establish a general
improvement. After the guard change all 32 Intro250 MIDI files and CPU
renders reproduced byte for byte. Hybrid replay matched 12,609,373
frames. The 2,880-zone bank estimate is 29,999,414 bytes. The prose
stream gave identical MIDI and 40.8 ms minimum margin after startup.
Independent readings remain sealed.

Use the same shell helpers as in the vowel filtering experiment.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
python "$s/measure_intro.py" "$w/four-books" "$w/bvoice24/english.udpipe"
for ms in 120 250; do
    params=$(python - "$w/bvoice24/phrase-model.json" "$ms" <<'PY'
import json,sys
model = json.load(open(sys.argv[1]))["breath_group"]
print(json.dumps(dict(breath_group=dict(model,intro_ms=int(sys.argv[2])))))
PY
)
    variation bvoice24 "intro$ms" "$params"
done
evaluate_rhythm 32 wide intro120 intro250
python "$s/measure_phrasing.py" "$w"/{bvoice24,intro120,intro250}-wide
python tools/check_bank.py "$w/intro250"
python tools/benchmark_synth.py "$w/intro250" "$w/intro250-wide"/*.mid
python "$s/check_stream.py" "$w/intro250" "$w/intro250-stream" --long-first --prose
```
