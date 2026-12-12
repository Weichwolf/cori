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
