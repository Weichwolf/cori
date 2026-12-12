# Alternating sample, patch and decoder experiments

Start with the [dynamics decoder](decoder.md) on trixie. The following
calibration uses inventory readings. Keep all development audio out of
the training path. The same speaker, source bank and pronunciation data
are shared across the experiments. Training windows are allowed to
overlap the bank sources. These results do not establish generalization
to independent test chapters.

```sh
src=sounds/speech
w="$PWD/local/cori-speech"
corpus="$w/four-books"
bank="$w/dynamics"
fit="$w/joint-fit"
python "$src/calibrate_voice.py" "$corpus" "$bank" "$fit" --count 3
python "$src/realign_book.py" "$bank/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$fit/clean" "$fit"
python "$src/fit_pcm.py" "$bank" "$w/gains.json" --fit "$fit"
python "$src/fit_parallel.py" "$fit" > "$w/filter.json"
make_variant() {
    python "$src/joint_voice.py" "$1" "$bank" "$w/$1" --corpus "$corpus" \
        --profile "$w/gains.json" --settings "$w/filter.json" --stress "$w/stress-clock.json"
}
make_variant full
python "$src/stress_clock.py" "$corpus" "$w/full" "$w/stress-clock.json"
for name in phase filtered shaped combined longer smooth restrained distinct articulate localgate cadence
do
    make_variant "$name"
done
python "$src/held_takes.py" "$corpus" "$w/full" "$w/holds.json" --jobs 5
python "$src/link_bank.py" "$corpus" "$w/full" "$w/holds.json" "$w/takes" --count 150 --held
```

## Method

* Compile 77 passages, 2,182 words. Normalize the alignment labels with
  the compiler tokenizer to avoid interpreting parentheses as an unknown
  phone. Preserve the original text used for compilation.
* For each decoded note, integrate the actual Q15 clock at its storage
  rate. Keep a linear approximation to corrections at each rendered
  frame using the eight oscillator taps, overlapping notes, CC2 gain,
  and eleven complementary zero-phase source bands. Interpolate phone
  gains across the source. Protect the endpoints, loops and inhalations.
  In the backward model the gain varies at the centre tap. Export applies
  the gains to the source samples before interpolation. Rounding and
  peak attenuation are validated after export. One very quiet region
  retained its original PCM because the correction lowered its peak
  below the builder threshold.
* CUDA Adam with seed 415 minimizes absolute level-centred log-Mel error
  at 12 positions per matched word. Window lengths 440, 1102 and 1764
  frames have weights 0.22, 0.50 and 0.28. Add 0.20 times relative
  level error, plus 0.22 and 0.15 times mean squared phone coefficients
  and adjacent-band differences. Gains are bounded by 5 dB. Of ten
  epochs, epoch five minimized loss on inventory tracks divisible by
  five, moving it from 7.01183 to 6.96194. This is a proxy with frozen
  MIDI. Recompile text after exporting each bank.
* Search integer parallel BP12 cutoff, resonance and CC53 depth with
  a stationary frequency-response approximation on matched phone
  centres. Only vowels improved on separate inventory tracks, from
  5.45483 to 5.45278 with controls 104, 12 and 8. The effect is tiny.
  Actual replay uses the time-domain filter and scheduled controller.
* Enumerate 50–110 ms takes at each nucleus's original source centre.
  Reject insufficient margins, unstable pitch and poor loop matches.
  Trade later loop entry against endpoint pitch and level drift.
  Preserve the short gate option. Pack additional low-cost one-shots
  at 22,050 Hz and recheck all page accounting. All 114 nuclei could
  be extended. The held-take variant also exchanges 150 regions for
  context recordings based on 19,338 hold requests from 4,113 texts.
* The phase model adjusts MIDI attack times for pitch-period continuity.
  The repeat cost discourages selecting a file already heard in the
  preceding 600 ms of a candidate path. Pruning still keeps one best
  path per ending address, so this is approximate. Stress corrections
  shrink median phone duration residuals towards zero by sample count.
  Validation log-duration MAE on 11,924 vowels fell from 0.28375 to
  0.27301 before refitting on all 56,510 vowels. Local gates bound the
  amount of whole-word timing error absorbed by one vowel. The cadence
  setting relaxes this bound for multisyllabic phrase endings.

## Evaluation

Use the [development commands](bank-rebuild.md#development-listening)
with one fresh output folder per bank. Each run compiles all text and
writes all MIDI files before the comparison recordings enter evaluation.
Check input identity, replay bytes, early releases and serial scheduling
across runs. For example, in Bash run the following.

```sh
cases=()
for name in dynamics phase shaped filtered combined longer full smooth restrained takes distinct articulate localgate cadence
do
    cases+=(--case "$w/$name" "$w/$name-dev")
done
python "$src/joint_report.py" "${cases[@]}" > "$w/joint-results.json"
python "$src/check_stream.py" "$w/cadence" "$w/cadence-stream" --long-first --prose
python tools/check_bank.py "$w/cadence"
python tools/benchmark_synth.py "$w/cadence" "$w/cadence-dev"/*.mid
```

Across 345 words in 12 development readings, median duration error
stayed at 40 ms. The p90 column reports its tail. Weak joins have
normalized 20 ms periodicity below 0.65. Loop share counts frames past
the first loop end during held notes before Note Off. Flags exclude
periodic impulses. The natural readings have 56 flags. The flag count
is a listening aid. Independent alignment runs can shift small differences.

| Variant | Mel dB | F0 cents | p90 ms | Flags | Weak joins | Retriggers | Loop share % |
|---|---:|---:|---:|---:|---:|---:|---:|
| dynamics | 7.33 | 133.24 | 126.0 | 57 | 79/344 | 5 | 61.4 |
| phase | 7.37 | 134.97 | 120.0 | 57 | 48/344 | 5 | 61.5 |
| shaped | 7.3 | 136.39 | 130.0 | 65 | 78/342 | 5 | 61.3 |
| filtered | 7.32 | 133.24 | 126.0 | 59 | 83/344 | 5 | 61.4 |
| combined | 7.3 | 133.24 | 120.0 | 65 | 47/342 | 5 | 61.4 |
| longer | 7.31 | 135.68 | 120.0 | 62 | 83/342 | 5 | 23.8 |
| full | 7.33 | 136.39 | 120.0 | 61 | 47/341 | 5 | 24.7 |
| smooth | 7.38 | 140.45 | 130.0 | 69 | 44/341 | 5 | 22.5 |
| restrained | 7.3 | 141.82 | 126.0 | 72 | 40/342 | 5 | 22.5 |
| takes | 7.36 | 134.97 | 120.0 | 65 | 46/315 | 5 | 21.0 |
| distinct | 7.33 | 133.97 | 120.0 | 61 | 47/343 | 1 | 24.6 |
| articulate | 7.33 | 136.57 | 120.0 | 68 | 48/340 | 1 | 24.7 |
| localgate | 7.24 | 136.39 | 140.0 | 67 | 49/333 | 1 | 15.1 |
| cadence | 7.3 | 136.75 | 130.0 | 69 | 50/340 | 1 | 22.6 |

Here phase changes MIDI, shaped changes the PCM, filtered enables the
patch and its CC53 control, and combined applies all three. Longer
changes nucleus recordings, storage and the minimum gate setting.
Full adds those changes to combined. Smooth and restrained alter wheel
feedback on full. Takes and distinct are separate branches from full.
Articulate adds learned stress timing to distinct. Localgate and cadence
are alternative timings on articulate. See joint_voice.py for exact
settings. The PCM ablation recompiles the decoder with the new samples,
so MIDI feedback may change.

All 14 variants matched saved CPU replay and passed the DIN and release
checks. Cadence rebuilt byte-identically, occupied 29,998,186 bytes and
matched CPU on 4,893,429 frames with the hybrid CUDA and CPU filter path.
Its 19-word first delivery left 45 ms margin after startup in a 21-block
run. This is less headroom than the baseline.

Listening to 06-0007 revealed the same 155 ms take twice within 204 ms
on “retreated”. Distinct removed the repeated take but exaggerated the
second vowel. The local gate cut it back. The localgate version rushed
“science” in 06-0059 by 210 ms. Cadence reduced that to 30 ms, though
the highly pitched vowel still catches the ear. On 06-0079 the longer
vowels have less obvious looping while “incantations” still sounds rough.
The filter alone was barely distinguishable. Keep dynamics as a control
and cadence as an experimental comparison. No convincing general
listening win or passing bank yet.

## Pulse and punctuation ablations

Run each from cadence before the same twelve-passage protocol.

```sh
python "$src/pulse_bank.py" "$w/cadence" "$w/pulse"
cp -r "$w/cadence" "$w/commas"
python "$src/comma_fit.py" "$corpus" "$w/cadence" "$w/commas.json"
cp "$w/commas.json" "$w/commas/phrase-model.json"
cp -r "$w/cadence" "$w/verbs"
python - "$w/verbs/phrase-model.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
model = json.loads(path.read_bytes())
model["verb_forms"] = True
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
PY
```

Pulse moves stable voiced regions 65% toward 214 Hz by interpolating
adjacent cycles in integrated phase. Keep the original edges, looped
notes, placement metadata and breaths. MIDI feedback measures the
changed waveform. The resulting bank changed 2,043 recordings.
The apparent 30 ms duration median coincided with pitch coverage
falling from 80.02% to 70.95%. Mel rose to 7.38 dB, pitch was 136.39
cents, and weak joins rose to 73/337. The wheel curvature p95 rose
from 59.68 to 59.91. “Liberty” and “fate” remained choppy. Reject.

Commas fits 12,784 aligned inventory gaps with one word of lookahead.
Use five folds by chapter and measure on Frankenstein inventory only.
Adding other books and regularized lexical offsets lowered mean absolute
error from 134.66 to 133.23 ms. Asymmetric weighting at 0.4 cut the
count of errors above +150 ms from 1,058 to 822 while increasing the
count below -150 ms from 699 to 1,025. Keep symmetric weights for
the replay. Results were 7.32 dB, 137.01 cents, 40 ms, 48/340 weak
joins and 66 flags. One more new gap exceeded 35 ms. In 06-0059 the
gap before “in” fell from 300 to 270 ms against no reference gap.
In 06-0052 the breath before “or” disappeared. Reject.

Verbs re-enables the existing auxiliary rule. Only 06-0052 changed.
In “did not read” the previously short /ɛ/ became /iː/ with a held
vowel between the /t ɹ iː/ and /iː d/ units. The ending against /d s/
still sounds indistinct. The aligned word error fell from 12.234 to
7.034 dB and the duration deficit from 220 to 110 ms. Pitch error
increased from 260 to 287 cents. Global medians matched cadence with
51/342 weak joins and 70 flags. Retain the pronunciation correction
as a regression case. All three trials passed MIDI replay and wire
checks. None qualifies as a general replacement.

## Selecting takes by waveform agreement

Use the verbs bank above. Collect adjacent events from the 1,416
Frankenstein inventory texts covered by the dictionary, giving 33,600
vowel joins and 7,820 ordered pairs. Search all four inventory books for
replacement recordings. Keep the MIDI address, storage rate and phone
sequence. Restrict candidates to at most the original page cost, 11 ms
duration change and 16 ms internal anchor displacement. Sample up to
twenty alternatives per eligible unit with seed 290. Existing cuts retain
the fitted EQ. Replacement cuts use raw recordings with the standard
edge windows. The scores use original audio around the anchors, so they
approximate the filtered and mixed-rate playback.

Resample four cycles onto 64 points per period for each edge. Penalize
weak cycle consistency and compare average periods at their best circular
alignment using FFT cross-correlation. Include pitch and level disagreement.
Use up to eight coordinate descent passes weighted by pair frequency, with
a fixed switching cost relative to the original bank. Each sweep holds the
other endpoint choices fixed during each individual update. The decoder
reselects its path and trigger times on the resulting bank.

```sh
python "$src/splice_graph.py" "$corpus" "$w/verbs" "$w/verbs-graph.json" --jobs 5
for variant in cycles many
do
    cost=.55
    if test "$variant" = many
    then
        cost=.15
    fi
    python "$src/cycle_selection.py" "$corpus" "$w/verbs" "$w/verbs-graph.json" \
        "$w/$variant" --penalty "$cost"
    python tools/check_bank.py "$w/$variant"
done
cp -r "$w/cycles" "$w/register"
python - "$w/register/phrase-model.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
model = json.loads(path.read_bytes())
model.update(pitch_strength=.97, register_gain=1., register_target=1.,
             register_weight=.6, pitch_feedback=1.)
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
PY
```

Run the development protocol above for each bank. For a paired comparison
use the same word, vowel sequence, ordinal and relative position in the
recording, and require the same note indices and addresses across runs.
Those addresses can point to different recordings.

```sh
python "$src/splice_reference.py" "$w/verbs-dev/audit/grids" \
    --entry "$w/verbs-dev" "$w/verbs" --entry "$w/cycles-dev" "$w/cycles"
```

On 72 matched joins the median maximum pitch step over four 5 ms
intervals fell from 15.47 to 14.45 cents against 11.06 recorded.
Level step fell from 0.816 to 0.520 dB against 0.487 recorded.
The median mel step remained high at 2.66 dB against 1.64 recorded.
This subset excludes changed paths and missing voicing. Across the
129 eligible baseline joins alone the pitch step was 21.33 cents against
9.71 recorded. These subsets differ substantially in difficulty.

### Syntax and transition results

Use the English EWT grammar and checksum in the dependency parsing
section of [the experiment log](experiments.md). Install ufal.udpipe
1.4.0.1 in the local compiler environment. The external grammar stays
on the text side.

```sh
grammar="$w/tooling/grammar/english.udpipe"
python "$src/breath_group.py" "$corpus" "$grammar" "$w/breath-location.json"
cp -r "$w/cycles" "$w/syntax"
cp "$grammar" "$w/syntax/english.udpipe"
python - "$w/syntax/phrase-model.json" "$w/breath-location.json" <<'PY'
import json, pathlib, sys
path, weights = map(pathlib.Path, sys.argv[1:])
model = json.loads(path.read_bytes())
model["breath_group"] = json.loads(weights.read_bytes())
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
PY
python "$src/check_stream.py" "$w/syntax" "$w/syntax-stream" --long-first --prose
```

Of 7,119 inventory clauses in five track folds, the classifier picked 88
cuts. The recording had a pause of at least 120 ms at 48 selected
positions. Only 06-0083 changed on development. Before “served” the
measured gap went from 0 to 300 ms against 410 ms in the recording.
The two groups sounded better separated. The following word still
started 650 ms early. This sparse comparison cannot establish general
pause accuracy.

| Bank | Changed cuts | Mel dB | F0 cents | Weak joins | Flags | Within 2 ms of an edge |
|---|---:|---:|---:|---:|---:|---:|
| verbs | 0 | 7.30 | 136.75 | 51/342 | 70 | 5 |
| cycles | 366 | 7.27 | 138.57 | 32/346 | 59 | 6 |
| register | 366 | 7.31 | 134.97 | 34/346 | 61 | 7 |
| many | 520 | 7.31 | 138.57 | 30/348 | 53 | 7 |
| syntax | 366 | 7.33 | 136.75 | 34/346 | 59 | 6 |

All used the same 12 texts and reference clips. All passed replay,
clipping and serial timing checks. Word duration medians stayed at
40 ms. The near-edge count locates isolated impulses relative to note
starts and rendered sample ends. In cycles two such candidates near
“paid” and “and” in 06-0007 merit review. Hearing did not clearly
separate these from consonants. “These” sounded closer to “dees” in
06-0083. “Liberty” and the end of “caprice” still sound spliced across
the three selection and register variants. No click-free claim.

Cycles rebuilt identically at 29,850,893 bytes from 5,112 alternatives.
The hybrid renderer matched CPU over 4,886,517 frames for cycles and
4,900,403 for syntax. Syntax used 29,851,871 bytes. Its 21 streaming
blocks had 2.45 s startup, 402 ms first delivery, 48 ms minimum margin,
no late blocks and identical playback from live messages and saved MIDI.
On the modern prose stream “half past nine” has an abrupt pitch movement
and “Thursday” has an indistinct initial consonant. Retain cycles and
syntax as experimental comparisons. The join results justify further
work on source selection, with remaining risks in pronunciation and
timing.
