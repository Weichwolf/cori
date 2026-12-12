> Historical notes from blofeld-src. Paths, local run names and emulator commands describe earlier experiments. See [the handoff](handoff.md) for current setup.

# Cori speech bank

The bank reads English text using reusable samples from Cori Samuel's
LibriVox reading of Mary Shelley's *Frankenstein* (1818). The Blofeld
holds the bank on a single polyphonic part. MIDI velocity selects the
multisample through `Velocity → O1 WT/Smp`. The note selects the sample
zone.

Text2MIDI compiles text into a complete Standard MIDI performance. It
uses a preloaded pronunciation index and word durations and vowel pitch
contours learned from Cori's training chapters. A spectral distance helps
choose between candidate joins. The compiler preserves the timing of
adjacent regions from the same take. At joins within vowels and sonorants
it measures the mixed sample tails in three overlapping windows and shifts
the MIDI onset by up to 3 ms to reduce level dips and peaks. For British
linking R, the compiler checks whether the next word begins with a vowel
and whether both recorded transitions are available. Comma timing uses
the median pause for the preceding clause length. Older models use their
existing punctuation medians.

MIDI2Speech has two playback targets. The Python player and Blofeld
receive the same MIDI performance and use the same prepared sample
bank. Any timing, modulation or expressive control used at playback
must be represented by the MIDI file and supported by the selected
patch. The Python comparison comes first and is against the original
audiobook. Only the accepted performance moves on to the Blofeld.

The sample player provides the existing one-part playback path. The
experimental tract renderer tests how well MIDI can carry continuous
pitch and articulation. Its Python-specific oscillator mix, noise
shaping and controller response still require a mapping measured on
Desktop 1.25. Qualify that mapping before treating any tract render as a
prediction of the hardware output. Keep the playback contract fixed
while comparing text compilers.

## Speak from the CLI

Run from the repository root with Python, NumPy and SciPy. Live playback
uses a PulseAudio or ALSA player.

```sh
bank="$PWD/local/cori-speech/release-bank"
python3 sounds/speech/speech.py --bank "$bank" "Good morning. How are you?"
printf '%s\n' "The sea was quiet." | python3 sounds/speech/speech.py --bank "$bank"
python3 sounds/speech/speech.py --bank "$bank" --wav /tmp/speech.wav \
    --midi /tmp/speech.mid --plan /tmp/speech.json "The sea was quiet."
```

The bank uses the UK MFA pronunciation dictionary. The offline compiler
can use the MFA CLI and `--g2p english_uk_mfa` for missing words. The live
compiler uses the UK IPA output of `espeak-ng` for missing words. The voice
audio comes from the sample bank.

```sh
python3 sounds/speech/speech.py --bank "$bank" --from-midi /tmp/speech.mid --wav /tmp/replay.wav
python3 sounds/speech/speech.py --bank "$bank" --stream
```

Send UTF-8 text to the stream on stdin. Clause punctuation or a newline
flushes a text block. A maximum lookahead of 22 words also lets a long
unpunctuated input advance. The output contains timed MIDI channel
messages and a completion record per block. `frame` is an absolute offset
in 44.1 kHz frames. `buffer_end` is the next block's start and `compile_ms`
is elapsed compiler time. Each clause advances by its performance duration
including the punctuation pause and the last Note Off. File padding applies
only at the outer boundaries. Load the speech patch on the destination before
sending streamed notes. MIDI files use 22,050 ticks per quarter at 120 BPM,
so each tick maps to one 44.1 kHz frame. The reader also accepts the older
25,000 PPQ files. MIDI replay loads only `bank.json` and the referenced PCM.

## Rebuild

The source is [Cori Samuel's LibriVox recording][audio]. The text is the
[1818 edition at Project Gutenberg][text]. The source fetcher checks the
Internet Archive's published checksums. Tracks 6, 13 and 22 are fixed
holdouts. Their PCM is used only in the independent reference checks.

```sh
work="$PWD/local/cori-speech"
recognizer=/absolute/path/to/vosk-model-small-en-us-0.15

python3 sounds/speech/fetch_corpus.py "$work/source"
python3 sounds/speech/prepare_corpus.py "$work/source" "$work/alignment" \
    --ffmpeg ffmpeg --recognizer "$recognizer" --jobs 6
mfa model download acoustic english_mfa
mfa model download dictionary english_uk_mfa
mfa model download g2p english_uk_mfa
mfa align "$work/alignment/clips" english_uk_mfa english_mfa "$work/textgrids" \
    --num_jobs 6 --single_speaker
bank="$work/v1-bank"
python3 sounds/speech/build_bank.py "$work/alignment" "$work/textgrids" "$bank" --budget 30000000
cp "${MFA_ROOT_DIR:-$HOME/Documents/MFA}/pretrained_models/dictionary/english_uk_mfa.dict" \
    "$bank/pronunciation.dict"
python3 sounds/speech/train_prosody.py "$work/alignment" "$work/textgrids" "$bank/prosody.json"
```

Corpus preparation uses FFmpeg and the Vosk Python package. Word
recognition anchors approximate audio intervals to the book text.
[Montreal Forced Aligner][mfa] supplies phone boundaries. Sample
selection and the checks use NumPy and SciPy. The UK dictionary and G2P
model are attributed separately in the sources below.

The builder selects diphones with representative and faster variants,
half-phone fallbacks and longer contexts that can span words. It budgets
longer contexts according to the remaining joins they can cover in the
training chapters, with extra weight on vowels. It measures candidate
spectra against the speaker's typical phone spectra. Each 16-bit mono sample has exact
zero endpoints with a positive first and last nonzero sample. Short
raised-cosine fades preserve increasing amplitude after the rising crossing
and decreasing amplitude towards the falling crossing. Report memory
including padded sample pages, catalogue alignment, and metadata.

`--tuned-samples 170` reserves nearby MIDI keys as extra pitch choices in
the Python model. The keys share one stored PCM region and change its
playback rate. The bank manifest lists these zones as key offsets. This
option is under development and still requires device qualification.

## Audiobook comparison

Use track 6 for development. The frozen holdout records 12 excerpts from
tracks 13 and 22 and the hash of the aligned corpus manifest. All three
tracks are reserved before the bank and prosody training. MIDI and Python
renders are produced from text before the comparison workflow opens their
matching reference audio.

```sh
out="$work/v1-evaluation/python"
python3 sounds/speech/book_cases.py "$work/alignment" "$work/textgrids" "$bank" "$out" \
    --holdout "$work/v1-evaluation/holdout.json" --g2p english_uk_mfa
mfa align "$out/synth" english_uk_mfa english_mfa "$out/synth-grids" --num_jobs 3 --single_speaker
cp "$out/synth-grids/cori/"*.TextGrid "$out/grids/"
python3 sounds/speech/compare_book.py "$out/clips" "$out/grids" "$out/result"
```

The file `midi-pauses.json` lists gaps over 35 ms between the last
Note Off of all active voices and the next Note On. The next clause's
first word and punctuation come from the text plan. Compare these times
with the audio and the aligned words when an apparent pause falls inside
a phrase. Silent sample tails and forced alignment can shift apparent
boundaries. The MIDI diagnostic leaves the acoustic scores unchanged.

The result includes level-matched full original/synthesized A/B WAVs,
word-aligned phrase comparisons, per-passage measurements, and aggregate
medians over the underlying word and voiced-frame comparisons. The Python
V1 measurement targets are 6.0 dB median word log-mel distance, 150 cents
median absolute voiced-frame pitch error and 25 ms median absolute
word-duration error. Retain 5.0 dB and 120 cents as stretch targets.
Cori's own readings of 150 repeated four-word sequences from distinct
Frankenstein training chapters measured 6.04 dB, 156.48 cents and 20 ms.
Those repetitions include changes in sentence context and illustrate
natural variation. `v1-targets.json` reports both sets of targets. The report
includes voiced coverage, 90th-percentile word errors, level differences in
each word's onset, body and release, and the timestamps of the largest
added pauses. The `word_melody` diagnostic measures the spread and correlation
of word pitches. Each pair uses the median F0 of frames voiced in both takes.
Centering log pitches within each passage removes register differences.
Passages with fewer than two comparable words are excluded. A constant
contour has undefined correlation. The signed duration error is negative for shorter words.
The matched word duration ratio divides total synthesized word time by
the corresponding recording time, excluding gaps. These diagnostics locate
problems for listening without importing the piano-specific limits from
the original Blofeld sound-matching procedure in blofeld-src.

Use a single comparison gain for the complete take and retain that gain
in its phrase excerpts. Review the full takes for intelligible pronunciation,
continuous transitions, natural sentence rhythm and Cori's voice quality.
Audible clicks and abrupt artificial transitions fail listening acceptance.
The `isolated_impulses` timestamps point to sharp events in both takes and
flag regular pulse trains at a voice pitch. Listen at those times to
distinguish synthesis artifacts from glottal pulses, consonants and
sounds already present in the source. Review the largest added gaps and
use the full takes to hear the rhythm around them.

Locate sudden changes across vowel joins with

```sh
python3 sounds/speech/measure_joins.py --suffix=--python "$bank" "$out/clips" \
    "$out/result/joins.csv" "$out/"*.mid
```

For a tuned bank the diagnostic integrates the MIDI pitch wheel to locate
each anchor in output frames. Add `--all-phones` to include consonants.
Compare each phone with the same phone inside uninterrupted samples. A
large change across a stop consonant may occur naturally.

The diagnostic compares two 25 ms windows centered 14 ms before and after
each join in the rendered audio. It reports the level step and the RMS
change in mean-centered log-mel bands. Two 30 ms windows centered 20 ms
on either side of the join measure the pitch step. The accompanying
`joins-summary.json` reports coverage and quantiles overall and by vowel.
Missing pitch measurements stay blank. Internal vowel anchors from a single
recording provide a local baseline. Compare like vowels and listen at the
reported timestamps. These local changes use a different time span and
reference from the word-level audiobook comparison.

## Matching the recorded phone envelopes

Prepare a new bank directory from the tuned inventory using only the
training split. The four-book manifest must exclude every reserved chapter.
The profile fitter selects the Frankenstein tracks to keep the recording
conditions consistent.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/phone_envelope.py \
    "$work/four-books" "$work/speech-tuned" "$work/envelope-continuous" --continuous
```

The fitter groups phone centers by adjacent sound classes and estimates
median levels and spectra. It applies bounded corrections to the PCM while
preserving the original phase of each analysis bin, sample lengths, MIDI
addresses and endpoint polarity. The output contains the resulting samples
and copies of the original selection metadata. The compiler still uses
the original observations for path scoring, and measures the updated PCM
for vowel insertion, pitch and join alignment. Omitting `--continuous`
interpolates only the corrections at the anchors. No spectral processing
or training profiles are needed during playback.

## Experimental phrase pitch

Train a compact text-side pitch predictor using the inventory-only corpus.
The corpus directory contains `clips.json`, `decoded/` and `textgrids/`.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/phrase_pitch.py \
    "$work/four-books" "$work/phrase-model.json"
```

`phrase_pitch.predict(text, model)` yields words and target frequencies
in Hz from the loaded JSON dictionary. It needs the current clause and its
punctuation. Training uses vowel centers from the inventory. Prediction
uses only text and model coefficients. Include the serialized model in the
budget for candidates that use it.

For a register experiment, pass `--reference-book 0` to center each
training book on the median voiced word pitch in the Frankenstein inventory.
The four-book corpus uses `track // 100` as its book index. Optionally add
`--residual-features 650` to fit a second regression on the remaining errors
in that inventory and fold the coefficients into the shared vocabulary.
Both steps run during training. Neither requires a recording at inference.

On 18 development passages (509 words), the unmodified model scored
6.76 dB, 134.97 cents and 40 ms with three new gaps over 35 ms.
Widening the predicted span to 1.55 gave 6.86 dB, 128.30 cents and
40 ms. Centering the books with a span of 1.23 gave 6.80 dB, 134.97
cents and 40 ms with four new gaps. With the 650-feature correction
and the same span, errors were 6.87 dB, 136.75 cents and 40 ms.
Keep register adjustment optional. These are development measurements.

The experimental compiler requires a bank with `bend_range` set to 2, 3 or 4,
a fitted `phrase-model.json` in the bank directory and one region per key
and selector. Optional regions marked `nucleus` provide sustained vowel
notes. They participate in duration correction and are excluded from
ordinary diphone selection. The compiler compares both sides of a proposed
insertion using the stored samples. It adjusts playback speed with pitch wheel
events and moves note times to preserve the overlap between samples.
It assumes tuned sample headers and a matching patch bend range. The default
fixed-rate bank cannot play this experiment. Use `sample_onsets.center_onsets`
before integrating the playback speed. The compiler centers the wheel for
steps within 5 ms of each trigger on the source timeline. Verify the saved
performance with `python3 sounds/speech/sample_onsets.py "$out/midi/"*.mid`.
For a biased oscillator or wider bends pass the matching options, for
example `--detune 96 --bend-range 3`. The bend range belongs to the patch.
Changing it requires compiling new MIDI as well as recomputing onset guards.

The initial redirect count in `runtime_sample_selection.asm` uses the
prepared pitch. The checker assumes instantaneous pitch updates, neutral
key tracking and one sample per key. The wheel is shared by all active
notes on the part. Hardware scheduling, controller smoothing and live
sample pitch response still need firmware measurements.

### Mixed storage rates

The tuned Python player accepts 44,100 Hz PCM and optional 22,050 Hz
one-shots on the same part. The output clock stays at 44,100 Hz.
`mixed_rate.pack(unit, samples)` low-pass filters before decimation
and checks both crossing directions. It returns None when it cannot
preserve the region or encode the key. Keep the original in that case.
Write the returned PCM with `write_sample` and the returned storage rate.

The manifest uses output frames for length and anchor positions. Its
`storage_rate` defaults to 44,100. Count actual stored PCM frames for
page allocation. For a half-rate region the tuned header offset is
0x13ffdc, giving a neutral increment of 0x4000. Only keys 8 through 116
fit this mapping with the fixed-rate flag clear. The player integrates
the shared wheel separately for each rate and reads the original stored
samples at the resulting Q15 positions. Pitch analysis uses a neutral
preview. The fixed-rate emulator profile writer cannot install this bank.

### Predicting word duration

The optional rhythm model estimates a multiplier for the existing word
duration from text, clause position, punctuation, neighbours and phones.
It fits a robust regression on the log of the aligned training duration
divided by the duration predicted from text. The coefficients are stored
in thousandths of a natural logarithm. Rebuild from the original tuned
bank with no rhythm adjustment. Use the resulting phrase model in a
separate copy of the same bank and audit its size with `book_cases.py`.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/word_rhythm.py \
    "$work/four-books" "$bank" "$work/rhythm-model.json"
```

Pass `--condition-on-duration` to include the initial word duration, time
per phone and final vowel in the regression. This option removes any old
rhythm adjustment in memory before collecting training examples. It
preserves the other phrase settings. Only models marked `timing_v2` use
the new inputs, which are available before sample selection.

For the short sustain experiment, train with this option on the transition-
shaped bank and set `duration_scale` to 1.0 in the resulting JSON. On 509
development words, median predicted duration error at clause ends fell
from 78.47 to 38.70 ms. Measured rendered error at those ends fell from
50 to 40 ms. On the 314 held-out words the medians were 6.18 dB, 103.70
cents and 35 ms with 83.99% voiced coverage. Total matched word time fell
to 91.35% of the original. Three additional gaps over 35 ms remain.

The output includes the source pitch model and the training track IDs.
The compiler reads these settings from `phrase-model.json`. MIDI replay
requires neither the training data nor the compiler's model.

To let the compiler lengthen vowels embedded in short samples, set
`open_vowel_ms` in the phrase model to a duration deficit in milliseconds.
A value of 65 was tested with the vowel loop bank. The compiler considers
replacing a short region with two recordings that meet inside the same
vowel. It checks the pitch, level and spectra at the proposed joins before
inserting a sustained vowel. If no pair qualifies it keeps the original.
This setting can improve the duration of clause-final words at the cost
of extra joins. It is disabled by default.

### Sustained vowels

Build a separate experimental bank from the tuned one-shot bank.

```sh
python3 sounds/speech/vowel_loop.py "$bank" "$work/loop-bank"
```

The builder searches for two rising crossings with matching 6 ms windows
inside each sustained vowel. Outer PCM cuts remain unchanged. It stores
the start and exclusive end in PCM frames in the playback manifest.
Header word 11 holds the restart skip, enable bit and partial tail.
Words 12 and 13 require the header page address added to the relative
page numbers returned by `loop_fields`. The first page holds 228 samples.
Subsequent pages hold 264 samples.

The compiler extends selected vowel notes by up to 75 ms when the word
is short. MIDI Note Off starts the amplifier release while the sample
continues looping. The Python approximation uses release control 22,
a 16-frame decay step and linear ramps between steps. The current fixed
patch writer does not install loop headers or this release setting.
Device response, precise release timing and refill boundaries require
firmware qualification.

The optional `--transitions` flag also searches vowel endings in ordinary
units. This can introduce extra pitch and level steps across joins.
The default `--duration-scale 1.1` multiplies the predicted word duration
when assessing a shortage. Test with `measure_joins.py` and the audiobook
comparisons before changing the bank.

### Vowel pitch movement

Train the three-point pitch contours only from aligned inventory audio.
Add the JSON fields to a copy of the tuned bank's phrase model. The
compiler interpolates the profiles in cents over the chosen notes,
including extended vowels, before smoothing and wheel quantization.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/vowel_pitch.py \
    "$work/four-books" "$work/vowel-shapes.json"
python3 - "$bank/phrase-model.json" "$work/vowel-shapes.json" <<'PYTHON'
import json, sys
from pathlib import Path
path, profiles = map(Path, sys.argv[1:])
model = json.loads(path.read_bytes())
model.update(json.loads(profiles.read_bytes()))
model["shape_depth"] = 1.0
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":"))+"\n")
PYTHON
python3 sounds/speech/measure_vowels.py "$out" python --baseline "$previous"
```

This diagnostic uses independently aligned vowels of at least 60 ms
with usable pitch estimates at 15%, 50% and 85% of the duration. The
signed movement is the pitch change between the outer two points.
Direction agreement includes only reference changes of at least 60 cents.
The paired comparison uses the intersection of measurable reference
vowels. Report coverage alongside the results. These diagnostics do not
replace the full word and passage comparison.

The optional `osc_detune` setting of 96 in the bank manifest models
a half-semitone offset in oscillator 1 and adds the same offset to each
tuned sample header. This permits up to 45 cents of wheel motion in
either direction at an onset in the model. Check that variant with
`sample_onsets.py --detune 96`. The default is 64. Use 64 for mixed-rate
banks that require key 116 at 22,050 Hz. The firmware patch writer does
not yet install the offset or tuned headers.

### Post-bend alignment

Set `phase_weight` and `phase_balance` in the phrase model to enable
the second alignment pass. The development candidate used 45 and 2
with oscillator detune 96 and the compensated sample headers described
above. The compiler integrates wheel events and checks the mixed waveform
at alternative Note On times within 3 ms of the planned trigger. The cost
balances cycle similarity, local level change and onset displacement.
The search preserves Note Off times, key order and sample selection.
It skips mixed-rate joins and leaves the stored samples unchanged.
This remains a model of instantaneous controller response.

Compare two evaluation directories with matching original recordings.

```sh
python3 sounds/speech/measure_periods.py "$out" "$previous"
```

The report uses a 20 ms window centred on each aligned vowel lasting at
least 40 ms. It finds the strongest normalized correlation over a range
of lags independently from the compiler. The level diagnostic compares
the central 240 frames with the two outer 240-frame windows. The report
uses the intersection of matched vowels across all three recordings.
A high correlation alone cannot establish a click-free join or a natural
voice. Check the A/B recordings as well.

### Phrase range and parallel filter experiment

The optional `pitch_span` in `phrase-model.json` scales predicted cents
around 214 Hz before the compiler fits the wheel to the recorded pitch.
The default is 1.0. A value of 1.48 widened the word pitch distribution
on the 18 development passages while leaving the bend range at two
semitones. Wheel changes still affect every active note.

For the optional parallel path, set `parallel_bp12` in `bank.json` to
a pair of raw cutoff and resonance values, such as `[73,31]`, and set
`balance_depth` in `phrase-model.json` to 11 or 22. The compiler routes
vowels and sonorants into the second filter through oscillator 1 balance
(CC53). Playback uses a dry first path, BP12 on the second path and
parallel routing. Zero balance sends the whole signal through the dry path.
The MIDI reader requires filter settings when the performance contains CC53.

The Python test uses the coefficient equations in
`doc/dsp56371/filter/dsp_filter_coefficients.txt` with a floating-point
recurrence and an assumed 5 ms controller ramp. The model omits fixed-point
per-sample rounding, clipping, voice release and hardware control scheduling.
The fixed-rate patch writer does not install this experimental configuration.
The stronger setting reduced the median vowel band deficit at 500–1000 Hz
on development data but increased the overall spectral distance from
6.66 to 6.70 dB. Leave the path disabled by default.

### Experimental breath control

Run the following once on an independent copy of the tuned bank. The
compiler reads the optional breath targets from the phrase model.

```sh
python3 sounds/speech/breath.py "$work/four-books" "$work/breath.json"
python3 - "$bank/phrase-model.json" "$work/breath.json" <<'PYTHON'
from pathlib import Path
import json, sys
path, targets = map(Path, sys.argv[1:])
model = json.loads(path.read_bytes())
model["breath"] = dict(json.loads(targets.read_bytes()), strength=0.42)
path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":"))+"\n")
PYTHON
```

Training measures phone levels relative to the upper quartile in each
inventory clip. Text compilation estimates the dry sum at the selected
phone anchors, including overlap and pitch changes. It encodes the
smoothed level differences in CC2 at most every 10 ms, with an initial
and final neutral value of 80. Check the serialized model in the budget
with `book_cases.py`. Replay uses only MIDI, the sample map and the PCM.

The Python amplifier currently assumes linear amplitude relative to
CC2 value 80 and a causal 5 ms ramp. The intended matrix route uses
Breath Controller (source 19) and Amplifier Level (destination 30).
The existing fixed-rate patch has no such route. Measure its depth,
base level and smoothing in firmware before treating these renders as
hardware predictions. This control affects every sounding voice on the
part and cannot independently fade two overlapping notes.

## Blofeld qualification

Install the accepted Python bank into a disposable profile. Use the same
MIDI files to compare the emulator output with each Python render. The
loader reads every region back and reports sample pages, catalogue pages,
and their alignment. `check_addressing.py` verifies the first and last
populated MIDI key in each catalogue.

The profile loader works on a disposable, SL-enabled Desktop 1.25 profile.
The tested source profile leaves selector 42 available. G127 in the copy
stores the Single and the Standard MIDI File selects the Multi edit
buffer. The disposable profile uses the exponential velocity setting.
In the bank's JSON, `selector`, `key` and `velocity` name the same sample.
The installed sample headers set bit 23 of the pitch word. This selects
a fixed increment of 0x8000 before FM. Pitch bend cannot change that base
rate. See `doc/dsp56371/samples/dsp_sample_stream.txt`. A tuned player
would need different headers and a verified mapping from MIDI keys to
catalogue entries throughout the bend range.
Manufacturer firmware and prepared NAND images stay local. Sample transfer
to a physical unit is outside the offline qualification.

Rebuild below 15,000,000 bytes after V1 and repeat the same measurements.
Compare the medians against V1 with allowances of 0.5 dB and 30 cents.

[audio]: https://archive.org/details/frankenstein_cs_librivox
[text]: https://www.gutenberg.org/ebooks/41445
[mfa]: https://montreal-forced-aligner.readthedocs.io/en/v3.3.10/

### Recorded transitions between phone centres

Apply this preparation once to the full-rate, envelope-matched bank.
Use the inventory-only four-book corpus. The learner restricts observations
to the Frankenstein training chapters and rejects reserved tracks.
It measures five spectra per transition and takes the median over at least
24 observations. Sparse pairs use phone and neighboring class profiles.
Adjacent transitions share the midpoint spectrum. The correction preserves
frame energy by default, fades out near cuts and skips looped regions.
Only the prepared PCM is required at playback.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/transition_spectrum.py \
    "$work/four-books" "$work/evenbias" "$work/flowfull"
python3 sounds/speech/measure_vowel_spectra.py \
    "$work/v1-evaluation/evenbias" python "$work/v1-evaluation/flowfull" python
```

The diagnostic compares the same reference vowels in both renders at
15%, 50% and 85% of the independently aligned intervals. It removes
the mean log level of each frame. Motion is the change in this spectral
shape from the first to the last frame. This is a diagnostic separate
from the per-word acceptance metric.

At depth 0.85 and zero level adjustment the 12 held-out passages scored
6.23 dB, 104.96 cents and 40 ms across 314 matched words, with 84.22%
voiced coverage and three new gaps over 35 ms. The 90th percentile
spectral error increased from 8.84 to 9.02 dB. The bank occupies
29,995,189 bytes including playback metadata and alignment reserve.
The speech is still audibly synthetic. Firmware playback remains unverified.

### MIDI note allocation and release audit

Two samples on the same channel and key can have different velocities.
The compiler must release the first note before retriggering the key.
This can cut through a crossfade. Reorder a tuned bank before compiling
its MIDI files with the following command.

```sh
python3 sounds/speech/region_layout.py "$work/timeshort" "$work/overlap"
```

The allocator minimizes pairs of distinct regions where one ends on
the phone that starts the other and both share a key. It solves a
linear assignment for each velocity layer, iterating until conflicts
stop decreasing. The sample files keep their names and PCM. The MIDI
key in each WAV header follows its new position. Recompile MIDI for the
new layout. MIDI from a previous bank can address different samples.

With the 2,766-region bank the conflict count fell from 1,725 to zero.
This does not exclude repeated triggers of the very same region.
For tuned banks, `book_cases.py` writes `early-releases.json` by integrating
the emitted wheel curve through Note Off at the storage rate of each
one-shot. Looped regions end through their release envelopes and are
excluded. On 18 development passages seven one-shots were shortened
before reallocation and none afterwards. A clean report alone cannot
establish that joins are inaudible.

### Quiet inhalations

Use `train_prosody.py --long-pauses` to include long non-comma pauses
in the punctuation medians. The previous 850 ms cutoff excluded most
full stops in the Frankenstein inventory. The median full stop changes
from 690 to 1,070 ms. The comma table remains unchanged.

`inhalation.prepare` accepts an inventory track and manually reviewed
sample boundaries. It prepares a 22.05 kHz one-shot with tapered ends
and zero crossings. Store the resulting unit and PCM in the tuned bank,
including the sample pages and playback metadata in the size audit.
The compiler excludes inhalations from the pronunciation inventory.
It schedules the longest fitting sample between clauses with 40 ms
clearance on either side and skips commas after fewer than five words.
A complete offline text has no trailing inhalation. Streaming treats
punctuated blocks as continuing because the next block can arrive later.
The ordinary MIDI note selects both key and velocity. No breath controller
or extra audio track is needed.

In the local quiet-air experiment, three reviewed cuts at -7 dB added
15 note pairs across 12 test passages. The bank uses 29,991,262 bytes.
For aligned word gaps of at least 240 ms, exclude 50 ms at both edges,
take the 90th percentile of 10 ms frame levels, and subtract the clip's
80th percentile level. Median relative levels were -38.64 dB for 30
reference gaps and -39.92 dB for 29 synthetic gaps. This measures
pause energy only. Three additional aligned gaps over 35 ms remain.

Word boundaries can vary between alignment batches. In development clip
06-0080, identical WAV files yielded different gap labels before
“phaenomena”. Check the MIDI and waveforms before attributing a small
change in an alignment metric to a synthesis change.

### Selecting longer recordings from actual compiler joins

Run `transition_usage.py "$work/four-books" "$work/quietair" "$work/usage.json"`
to count missing contiguous pairs and triples of planned regions. This
inventory-only pass excludes breath samples, held nuclei and boundaries
at silence. It reports skipped clips containing words without a dictionary
entry. Keep the input bank fixed for this pass. The counts refer to its
file names. The joined experiment used 3,939 inventory clips, covering
296,333 events. It added 111 regions and replaced 259 low-use alternatives,
preserving at least one recording of each original transition. The bank
includes four word-specific regions to distinguish “said”, “says”, “put”
and “side”. Reassign notes after changing the inventory and regenerate MIDI.

The local joined bank uses 2,880 addresses and 29,994,691 bytes. On the
12 reserved passages, the trigger count dropped from 871 to 821 and
the median spectral distance from 6.18 to 6.11 dB. Median duration error
increased from 30 to 40 ms. The voiced error was 104.96 cents at 83.36%
coverage, with three additional aligned gaps over 35 ms. Retain the
prior bank for timing comparisons.

### Recorded timing and missing transitions

Run `phone_timing.py "$work/four-books" "$work/joined" "$work/boundaries.json"`
to generate an optional replacement phrase model for a copy of this bank.
Each transition stores one character encoding the location of the boundary
between recorded phone centres at 64 levels. The compiler uses the split
for vowel timing and duration estimates. The optional `--weight` also
penalizes timing errors during selection. Reorder the string along with
the regions. Half-phone fallbacks now consume a single transition across
two notes, so the remaining clause can retain its pitch and duration plan.

The optional `short_gate_ms` setting limits early note-off adjustment for
held nuclei. With recorded splits and a 34 ms setting the 12 reserved cases
measured 6.21 dB, 104.33 cents and 40 ms. Leave these options disabled.

The `fallback_pairs` field in the transition usage report ranks transitions
that needed two half phones. Count actual compiler choices on inventory
text, excluding genuine pauses. The local bridged variant uses 350 longer
or lexical recordings and 150 targeted transitions over the quiet-air bank.
The number of split transitions across the same inventory texts fell from
2,095 with joined to 369 with bridged. On 18 development passages bridged
used 1,413 triggers and measured 6.40 dB, 134.97 cents and 30 ms.

On the 12 reserved passages bridged uses 29,997,224 bytes including the
catalogue reserve and metadata. Medians are 6.13 dB, 104.96 cents and
35 ms with 1,863 of 2,224 reference voiced frames compared. All 12 MIDI
replays matched the generated WAVs byte for byte. The aligner flags three
new gaps over 35 ms. In 22-0080 it assigns just 40 ms to “Clerval” and
places a 450 ms pause before “friend”. Listening places that pause before
“beloved”. Keep the uncorrected scores and check these boundaries by ear.
Word pitch spread remains compressed at 119.71 versus 189.38 cents.
The listening target and hardware qualification remain open.

### Tracking word pitch from text to MIDI

Run `measure_melody.py EVALUATION BANK VARIANT` after book comparison.
It reads lab text, the phrase model and aligned word pitch estimates.
Use identical text and model settings to those used for compilation.
The diagnostic pools word medians across all passages. It includes
differences in passage register. The main report centers each passage
for melody spread and uses comparable voiced frames for the pitch gate.

Using the bridged recordings, change only `pitch_span` in the phrase
model and `bend_range` in the bank. These are development results.

| Span | Semitones | Plan SD (cents) | Playback SD (cents) | Voiced error (cents) | Spectral error (dB) |
| --- | --- | --- | --- | --- | --- |
| 1.00 | 2 | 137.83 | 117.30 | 134.97 | 6.40 |
| 1.55 | 2 | 212.82 | 155.32 | 126.42 | 6.43 |
| 1.55 | 3 | 213.36 | 171.50 | 122.83 | 6.53 |
| 1.55 | 4 | 213.21 | 171.23 | 122.83 | 6.52 |
| 1.85 | 4 | 254.32 | 193.33 | 126.73 | 6.55 |

Comparable words vary slightly with alignment. All four experimental
settings preserved the expected address at all 1,413 note attacks per
setting in the instantaneous model. Keep the same 45-cent onset limit
with oscillator detune 96. Wider bend ranges use fewer wheel steps to
cover this limit.

The 1.55 span and three-semitone range on the 12 reserved passages
increased within-passage playback spread from 119.71 to 167.64 cents
(reference 189.58). Spectral error rose to 6.33 dB, voiced error to
110.31 cents and median duration error to 40 ms. Coverage was 82.55%
and four new gaps exceeded 35 ms. All 822 triggers selected the expected
address and all 12 SMF replays matched byte for byte. Storage was
29,997,242 bytes. Keep this as an experiment. The larger span also
amplifies incorrect predictions. Listen to 13-0039 for misplaced emphasis
and a markedly short stressed vowel.

### Phrase-final vowel duration

The local placement experiment starts from the bridged bank. In a separate
copy, replace the phrase model using the following commands. Keep the
inventory fit with the exact corpus and source bank it came from. Omit
`--groups` to train directly without caching intermediate statistics.

```sh
python3 sounds/speech/vowel_duration.py "$work/four-books" "$work/bridged" \
  "$work/placement-model.json" --groups "$work/vowel-length-groups.json" \
  --final-only --placement .65
python3 sounds/speech/measure_vowel_timing.py "$work/v1-development-place" vplace
```

The compiler adjusts each vowel after the word rhythm calculation. Training
requires a matching sequence of phone labels within an aligned word.
The fit used 132,083 inventory vowels. The lookup uses the vowel position
within the word, the following sound class, the planned duration in 20 ms
bins and the vowel identity. It falls back to broader groups for rare
contexts. The placement cost applies only to the last word of a clause.
It penalizes time added beyond the local vowel deficit. A short schwa or
near-close front vowel can also receive a held note when it lacks more
than 25 ms. Existing loop and join constraints still apply.

On 18 development passages the mean first and last vowel lengths of
multisyllabic clause-final words changed from 106.75 and 108.97 ms to
97.25 and 118.97 ms. Reference means were 83.00 and 129.74 ms. The first
vowel mean absolute error fell from 39.25 to 30.25 ms. The last vowel
error rose from 46.92 to 47.69 ms. These estimates depend on alignment.
The diagnostic compares matching vowel identities by ordinal position in
words with equal vowel counts. It reports coverage alongside errors.

A local stream run over the development text produced 63 blocks spanning
189.52 s. After loading the voice, compilation took 6.10 s total, with
p95 of 228 ms and a maximum of 246 ms. This measured the text compiler
and stdout writes only. It does not establish device scheduling latency.

With this placement setting, the 12 reserved passages used 29,998,002
bytes including metadata and catalogue alignment. All 824 modelled
attacks selected their intended keys. All 12 saved MIDI replays matched
the WAVs byte for byte. Median absolute word duration error changed from
35 to 30 ms, spectral distance from 6.13 to 6.21 dB and voiced pitch
error from 104.96 to 106.24 cents. Coverage was 1,853 of 2,224 voiced
frames. Three new aligned gaps exceeded 35 ms. For the 19 comparable
multisyllabic final words, the last vowel mean absolute error fell from
29.47 to 25.26 ms and the first vowel error rose from 32.63 to 34.74 ms.
Retain both banks. The placement model improves timing but leaves
significant audible differences, including the emphasis in 22-0070.

### Adaptive parallel bandpass experiment

For a separate copy of the placement bank, set `parallel_bp12` in
`bank.json` to the desired pair of controller values. Build the replacement
phrase model from inventory audio and regenerate MIDI.

```sh
python3 sounds/speech/speech_filter.py "$work/four-books" "$work/vplace" \
    "$work/filtered-model.json" --depth 24
```

The compiler renders the notes and wheel locally, computes the parallel
bandpass signal and compares ten dry/wet ratios every 10 ms near vowels.
It uses the complex FFT cross term when predicting the mixed power in
28 mel bands. The target is a quantized inventory median per vowel.
The compiler smooths the balance curve and emits CC53 changes. Playback
requires the parallel patch, the original samples and the MIDI stream.
It does not need the FFT, inventory or model.

The following results use 509 development words across 18 passages.
The paired comparison holds the original dry alignment fixed for every
variant. All four variants retained exactly the same notes, pitch bends
and waveform lengths. Positive mean changes indicate larger errors.

| BP12 settings | Maximum CC53 | Median distance (dB) | Mean change (dB) |
| --- | ---: | ---: | ---: |
| Dry | 0 | 6.3653 | 0 |
| 71, 24 | 36 | 6.4089 | +0.0223 |
| 83, 24 | 36 | 6.4123 | +0.0296 |
| 105, 24 | 36 | 6.3760 | +0.0190 |
| 109, 41 | 24 | 6.3577 | +0.0029 |

With independent alignments the last variant and dry run both measured
6.37 dB. The 109, 41 setting added 5,260 controller events. The bank
including the model used 29,998,831 bytes. Streaming the development text
took 6.79 s of compiler time for 189.52 s of scheduled audio. Keep the
filter optional. It did not improve perceived fluency in clip 06-0011.

A separate development experiment restored the original interior of
902 regions with unchanged source durations, preserving the outer fades
and matching local RMS over 25 ms. Full restoration gave 6.63 dB and
a half blend gave 6.42 dB. Restoring only part of the original level
variation gave 6.35 dB and 134.97 cents versus 133.24 cents dry. None
of these variants advanced to the reserved passages.

### Pitch continuity in sustained vowels

Set `pitch_strength` and `pitch_feedback` in the phrase model. The
defaults are 0.9 and 0.0. Strength scales the requested correction
from the recorded sample pitch to the text prediction. With positive
feedback weight, the compiler measures the provisional mix after phase
alignment. It removes short fluctuations from each voiced run with an
18 ms Gaussian smoother. Odd reflection at the endpoints preserves a
linear pitch glide. The correction is bounded to 80 cents before
weighting. The final pass reapplies the sample selection guard, remaps
note times and realigns the joins. Only MIDI is sent to the renderer.

```sh
python3 sounds/speech/measure_continuity.py "$work/v1-evaluation/vplace" python \
    --compare "$work/v1-evaluation/bendlight" python
```

The diagnostic uses nine pitch and RMS estimates at 5 ms spacing within
each vowel lasting at least 70 ms. Pitch uses normalized autocorrelation
over 24 ms with fractional lag interpolation. The report lists median and
p90 in that order. Span is the absolute difference between the endpoints.
Curvature is the mean absolute second difference per vowel. The largest
step is the maximum absolute first difference per vowel. The comparison
retains the same reference vowel indices across all requested variants
and reports how many estimates were available before intersection.

Across five development variants and the placement baseline, 210 of 322
eligible reference vowels had comparable estimates in all six renders.
At strength 0.65 and feedback 1.0, the median largest step fell from
15.87 to 12.11 cents (original 11.59). Median pitch curvature fell from
4.93 to 4.46 cents (original 2.52). The 40 ms span also fell from 36.37
to 33.77 cents, moving away from the original 47.30. On 509 development
words the median spectral distance fell from 6.37 to 6.27 dB while the
voiced pitch error rose from 133.24 to 138.57 cents.

On the 12 reserved passages the same settings used 29,998,045 bytes.
All 824 modelled triggers selected the expected keys, with no early
one-shot releases. Each of the 12 saved MIDI files replayed byte for
byte. The spectral median fell from 6.21 to 6.04 dB, the pitch error
rose from 106.24 to 114.69 cents and the duration error stayed at 30 ms.
Voiced coverage was 1,879 of 2,224 frames. Three additional gaps above
35 ms remain. Word pitch spread decreased from 120.81 to 108.14 cents
against a reference spread of 189.14 cents on the candidate's aligned
words. On the 142 shared vowels of 191 eligible, p90 of the largest
5 ms step fell from 45.95 to 30.26 cents (reference 29.37). Median
40 ms span decreased from 38.53 to 30.94 cents (reference 48.18).
The comparison in 13-0039 still exposes rushed and weak emphasis.

Under concurrent CPU load, the 63 development blocks took 16.44 s
to compile for 188.90 s of scheduled audio. The longest block took
747 ms and the p95 was 510 ms. This exceeds the nominal 450 ms
preroll for some blocks. The sustained rate alone cannot establish
a live startup latency guarantee. Keep the two-pass mode optional.

### Independent register and vowel controls

The optional `register_gain` and `gesture_gain` phrase model fields adjust
two parts of the pitch target independently of `pitch_strength`. The
register follows the predicted word pitches in cents, with 38 ms Gaussian
smoothing across sample boundaries. The gesture follows the vowel contour
with 10 ms smoothing. Both are corrections relative to the contribution
already present in the wheel. The measured pitch feedback pass runs after
these adjustments. No additional controller or playback data is needed.

For the local sungfull experiment, start with the placement bank and set
`pitch_strength` to 0.65, `pitch_feedback` to 1.7, `register_gain` to 1.0
and `gesture_gain` to 1.25. Recompile the MIDI. On 509 development words,
pitch spread within passages increased from 102.88 to 132.85 cents
relative to bendlight. The median pitch error decreased from 138.57 to
131.55 cents. Spectral distance increased from 6.27 to 6.34 dB.

The compiler batches autocorrelation windows from each stored recording.
The FFT length covers the full signal plus the largest tested lag. All
37,078 windows from the 2,880-region bank agreed with the scalar detector.
The interpolator expands the half-phase tap table once to avoid per-frame
tap reversal. Tests cover all 32,768 fractional positions. The 12 existing
bendlight MIDI files produced byte-identical audio after this change.

On 12 reserved passages, sungfull used 29,998,085 bytes, with all
824 expected keys and no early one-shot releases. Replaying each of
the 12 MIDI files reproduced the corresponding Python audio byte for
byte. Against bendlight, median spectral distance rose from 6.04 to
6.14 dB, pitch error fell from 114.69 to 107.07 cents and word duration
error rose from 30 to 40 ms. Coverage was 1,876 of 2,224 voiced frames.
Pitch spread rose to 129.14 cents (reference 188.51). Of 191 eligible
vowels, 140 were comparable across both renders. Median 40 ms pitch
span increased from 30.94 to 47.84 cents (reference 49.44). The p90 of
the largest step rose from 27.98 to 35.41 cents (reference 29.76).

Four new gaps over 35 ms were reported. In case 13-0061 the aligner
assigns the preceding word ending to “where” and reports the 380 ms
gap before “the”. MIDI triggers the first /w/ after the pause at
2.074 s. Listening confirms that “where” follows the pause. Retain
the original scores to make the alignment error visible. The variants
remain experimental.

A local run after the compiler optimizations processed 63 blocks in
7.55 s for 190.11 s of scheduled audio. The p95 compile time was 247 ms
with a maximum of 279 ms. The timings exclude voice loading and are
specific to the host load during that run.

### Brief introductions and pronunciation review

The local shortintro experiment starts with sungfull. Put each output
below in its own bank copy as the corresponding model or manifest.
Do not write through links to earlier experiments.

```sh
python3 sounds/speech/comma_timing.py "$work/four-books" "$work/sungfull" \
    "$work/shortintro-model.json"
python3 sounds/speech/pronunciation_review.py "$work/four-books" as \
    --bank "$work/shortintro" --output "$work/reviewed-bank.json"
```

The comma fit uses adjacent aligned words from inventory chapters of
Frankenstein. It considers an introduction of one word with at least ten
observations. In a majority of takes the word must last less than 270 ms
and the following pause less than 100 ms. This selects “and”, “but” and
“oh”. With `linked_commas` enabled, phrasing and pitch prediction attach
the introduction to the following words. The stream waits past this
comma while retaining the newline, end-of-input and word-count bounds.
A pause-only model also selected longer words such as “therefore”.
It shortened 06-0073 too much. The shorter list still understates the
emphatic “and” in 06-0036, but fixes the detached “and” in 06-0062.

The pronunciation tool evaluates a specified two-phone word using the
median normalized spectrum of its initial vowel in the training audio.
Review the proposed vowel and listen to examples before adopting the
new manifest. The local shortas experiment keeps the voiced final /z/
and replaces the /ej/ prediction for “as” with /a/ based on 443 inventory
tokens. The suspected dictionary issue surfaced while listening to
reserved passage 22-0070. No reserved samples or measured reference
trajectories entered synthesis. Treat this as a targeted correction,
not independent evidence of generalization. In development passages
06-0033 and 06-0052, spectral distances for the word fell from 7.54 and
6.51 to 6.53 and 6.46 dB, but absolute duration errors grew by 30 and
20 ms. The shortas MIDI differed from shortintro in only 13-0052 and
22-0070 among the 12 reserved cases. In 22-0070 “as” went from 260 to
120 ms compared with 110 ms in the recording.

Storage was 29,998,269 bytes. All 826 expected addresses were selected
in the model. There were no early one-shot releases. Each of the 12
saved MIDI files replayed byte for byte. The medians were 6.14 dB,
108.24 cents and 35 ms. Voiced coverage was 1,867 of 2,224 frames.
Three new aligned gaps exceeded 35 ms. Alignment batches can change
individual boundaries even on unchanged audio. Overall fluency remains
below the listening target.

### Replacing infrequent regions with longer recordings

The inventory pass in transition_usage.py also reports replacement_order.
It retains a take of each diphone and protects loops, held vowels, breaths
and lexical regions. Lower use counts come first, with larger stored
regions first on ties. The shortas pass compiled 3,939 of 6,490 inventory
texts without unknown words. It used 2,817 of 2,880 regions.

On 18 development passages, increasing JOIN_COST from 2.8 to 5 and 9
reduced the note count from 1,415 to 1,414 and 1,413. A separate trial
kept 2.8 and replaced the first 40 or 100 regions with recorded sequences
of three to seven phones. Rank missing sequences with at least 12 uses
and four source candidates by uses times (phone count minus two) raised
to 0.52. Reallocate MIDI keys after packing. Both layouts retained all
1,466 distinct diphones and had zero early releases.

| Bank | Bytes | Notes | Median dB | Median cents | Median duration error (ms) | New gaps over 35 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shortas | 29,998,269 | 1,415 | 6.34 | 131.55 | 30 | 2 |
| flow40 | 29,996,053 | 1,403 | 6.34 | 132.22 | 30 | 2 |
| flow100 | 29,993,457 | 1,400 | 6.36 | 132.22 | 30 | 2 |

The 90th percentile pitch step across measured vowel joins decreased
from 163.73 to 154.87 cents with flow100. The median stayed at 58.48.
The sets of measured joins differ. Listening to 06-0073 revealed the
same misplaced break before “therefore” in both versions. The aligned
gap was 380 ms compared with 50 ms in the recording. Keep shortas for
now. These experiments used development text only.

### Pauses around one-word asides

Run comma_timing.py with the four-book inventory, shortas bank and a
new phrase model path. The attachedaside bank uses that model with
the unchanged shortas recordings. For words isolated by two commas,
measure both pauses only if the adjacent words match the alignment.
Require ten inventory examples and a majority of preceding gaps below
100 ms. This selects “however”, “indeed”, “perhaps”, “sir”, “therefore”
and “too”. Group these words with the preceding clause for pitch and
sample planning. Streaming waits for a possible single-word aside and
respects newlines and the 22-word limit.

The training diagnostic excludes each track in turn. Of 781 aligned
asides it attached 161, of which 155 had a short preceding gap. This
measures the selected boundaries only. It does not establish how long
the following pause should be.

Only 06-0073 changed among 18 development MIDI files. The gaps before
and after “therefore” changed from 380 and 70 ms to 0 and 380 ms.
The recording has 50 and 420 ms. The audible break after “Elizabeth”
is gone. The word onset error fell from 740 to 210 ms, but the word
itself is 190 ms too long and its pitch error rose from 256 to 305
cents. The development medians were 6.34 dB, 130.89 cents and 30 ms.
All 1,416 note attacks selected the expected regions.

The bank occupies 29,998,342 bytes. The stream compiled 189.26 s of
development audio in 10.27 s across 60 blocks, excluding input wait.
All 12 reserved MIDI files and their PCM renders matched shortas byte
for byte. Those passages provide no evidence for this new rule.

### Separating timing predictions from playback

Use measure_word_pace.py to recompile the text of an existing evaluation
with its original bank. The tool records the final duration plan before
region selection. It reads the reference and rendered word boundaries
only after planning. Use matching labels, dictionary and G2P settings.

```sh
run="$work/v1-development-contextpace"
python3 sounds/speech/measure_word_pace.py "$work/asideaudit" "$run" attachedaside
python3 sounds/speech/measure_word_pace.py "$work/paceaudit" "$run" contextpace
```

To reproduce the second model, use word_pace.py with the four-book
inventory, a bank rebuilt with comma_timing.py and a new output path.
Install the resulting phrase-model.json in a copy of the input bank.
The fit used 108,110 aligned training words. Robust regression estimates
a millisecond correction from the existing duration plan, phone and
vowel counts, neighbouring word frequencies, position and support for
the lexical timing profile. The adjustment preserves relative phone
lengths and is limited to 24 percent of each planned duration.

The following mean absolute errors in milliseconds cover the same 509
development words. The three columns measure separate differences and
cannot be added.

| Model | Plan to original | Render to plan | Render to original |
| --- | ---: | ---: | ---: |
| attachedaside | 40.09 | 29.13 | 45.58 |
| contextpace | 39.53 | 28.86 | 45.25 |

Both renders measured 30 ms median and 110 ms at the 90th percentile.
For the 59 clause endings the mean absolute rendered error decreased
from 58.47 to 56.61 ms. In 06-0062 the shortfall on “dawn” fell from
200 to 160 ms but “joy” went from 10 ms long to 50 ms short. Listening
to that passage revealed little improvement in rhythm. Median spectral
distance increased from 6.35 to 6.37 dB and pitch error from 131.55
to 132.22 cents. Both runs had two new gaps over 35 ms. All 1,419
contextpace attacks selected their intended regions with no early
releases. The compiler used 8.19 s for 189.42 s of scheduled audio,
excluding input waits. Keep the correction experimental and leave the
reserved evaluation untouched.

The audited rebuilds include all inventory chapter IDs used for the
comma and word pace fits. The earlier comma manifest listed just the
chapters used for introductions. Refit both models and compare all
fields except comma_tracks and pace_tracks to the original experiment.
These fields matched exactly in the local rebuilds. Including the
expanded provenance, asideaudit used 29,998,670 bytes and paceaudit
used 29,999,339 bytes.

### Vowel dynamics over MIDI Breath Controller

Generate the inventory profile and install it in a fresh copy of the
audited aside bank. Keep the new phrase model separate from the source.

```sh
python3 sounds/speech/vowel_energy.py "$work/four-books" "$work/asideaudit" \
    "$work/articulation-levels.json"
python3 - "$work" <<'PYTHON'
from pathlib import Path
import json, sys
root = Path(sys.argv[1]).resolve()
base = root/"asideaudit"
for name, strength in [("vgain45",.45),("vgain90",.90)]:
    dest = root/name
    dest.mkdir()
    for f in ("units","bank.json","prosody.json","pronunciation.dict"):
        (dest/f).symlink_to(base/f)
    model = json.loads((base/"phrase-model.json").read_bytes())
    profile = json.loads((root/"articulation-levels.json").read_bytes())
    model["breath"] = dict(profile,strength=strength)
    (dest/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
PYTHON
```

Training used 71,756 inventory vowels from the 1818 reading. Measure
24 ms RMS windows at 15, 50 and 85 percent of the vowel duration,
relative to each excerpt's median vowel centre. Quantize the medians
for each clause position, vowel position within the word and duration
class in tenths of a dB. Require at least 30 observations per class.
The compiler places these targets on the selected regions, including
sustained nuclei, and measures the dry MIDI render after pitch and
phase adjustments. CC2 returns to neutral between distant targets.
Playback uses the existing approximate amplifier model. Hardware
gain response and smoothing remain unverified.

For runs with one common MIDI directory and separate clip suffixes,
compare the same boundaries across variants.

```sh
python3 sounds/speech/measure_vowel_energy.py "$work/v1-development-vgain" \
    asideaudit vgain45 vgain90
```

The comparison checks that all channel events except CC2 and the audio
length are unchanged. It matches vowel sequences against the recording
and excludes vowels shorter than 40 ms on either side. The slope column
measures median absolute error in the level change from 15 to 85 percent.
The development run matched 545 of 614 eligible reference vowels.

| Version | CC2 events | Median level error (dB) | Slope error (dB) | Word log-mel distance (dB) |
| --- | ---: | ---: | ---: | ---: |
| asideaudit | 0 | 2.39 | 2.64 | 6.35 |
| vgain45 | 8,434 | 2.21 | 2.44 | 6.33 |
| vgain90 | 10,168 | 2.28 | 2.45 | 6.34 |

Select vgain45 for the reserved comparison. Its bank uses 29,999,608
bytes. Compilation of 60 development blocks took 12.24 s for 189.26 s
of audio excluding input wait. The longest compile took 484 ms. This
exceeds the current 450 ms initial lead. The measurement does not
guarantee uninterrupted real-time playback.

For the frozen passages use shortas as the dry baseline. Its MIDI was
identical to attachedaside on these texts. The 4,897 added CC2 events
preserved all other channel messages and clip lengths. Across 326 of
354 eligible vowels the median level error fell from 2.40 to 2.24 dB
and the slope error from 2.48 to 2.35 dB. Word body level error fell
from 2.29 to 1.95 dB, while onset error rose from 3.55 to 3.57 dB.
Independent alignment gave 6.15 dB, 108.24 cents, 30 ms and 1,863 of
2,224 comparable voiced frames. Three new gaps exceeded 35 ms. Timing
differences from the baseline reflect alignment variation. All 826
sample addresses matched, no one-shot ended early and all 12 MIDI
replays reproduced the evaluation WAVs byte for byte. In 22-0070 the
voice still lacks the recorded melodic range. Across the reserved
passages the word pitch standard deviations were 129 cents for vgain45
and 189 cents for the recording. The listening target remains unmet.

### Phrase register feedback

Use measure_register.py with a bank, an evaluation directory and the
variant suffix. It compares text predictions before feedback with the
two aligned word pitches. It removes each passage mean before pooling
pitch spreads and correlations. Final-word medians instead use a fixed
214 Hz centre and the same comma links as the text compiler. Integrate
the times at either wheel limit across all intervening note and CC
events, excluding the initial MIDI preroll.

```sh
python3 sounds/speech/measure_register.py "$work/vgain45" \
    "$work/v1-development-gentlereg" vgain45
python3 sounds/speech/measure_register.py "$work/gentle3" \
    "$work/v1-evaluation/gentle3" python
```

Start from vgain45 and copy its bank and phrase model to fresh files.
Set register_target and register_weight in the phrase model and
bend_range in the bank. The pitch feedback pass estimates the slow
error between the preliminary MIDI render and the scaled predicted
register plus the original vowel gesture. It ignores unvoiced frames
and extreme pitch estimates, clips local residuals to 180 cents and
smooths them with a 55 ms Gaussian. Low voiced coverage attenuates
the correction. The overall pitch_feedback gain of 1.7 applies to
both this weighted error and the existing fast smoothing term. Reapply
the note-on limits and recompute note times after correcting the wheel.
The playback patch must use the same bend range as the compiler.

The following development measurements cover 18 passages. Correlation
uses the recorded and rendered word pitches. The final column is the
percentage of playback time at the wheel limits.

| Variant | Target | Weight | Bend range | Spread (cents) | Correlation | F0 error (cents) | Mel error (dB) | Limit (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vgain45 | Off | 0 | 2 | 132.66 | 0.652 | 131.55 | 6.33 | 4.15 |
| followone | 1 | 1 | 2 | 116.52 | 0.666 | 136.88 | 6.43 | 14.57 |
| followwide | 1.35 | 1 | 2 | 147.85 | 0.668 | 129.90 | 6.48 | 23.11 |
| gentle2 | 1.45 | 0.32 | 2 | 143.05 | 0.667 | 126.42 | 6.36 | 12.16 |
| gentle3 | 1.45 | 0.32 | 3 | 154.74 | 0.707 | 122.26 | 6.43 | 2.92 |

The gentle3 render moved the final-word median from -95 to -160 cents
compared with -197 in the paired recording. All 1,416 intended sample
addresses were reached with no early releases. Among 204 common vowels
the 90th percentile of the largest 5 ms pitch step rose from 50 to
58 cents compared with 38 in the original. The wider range still has
audible costs. Under concurrent load the 60 streaming blocks took
22.54 s to compile for 190.02 s of audio. The longest block took
1.42 s, exceeding the 450 ms lead.

The frozen gentle3 run used 29,999,654 bytes. All 826 note attacks
selected their expected samples. No one-shot ended early. Recompiling
the 12 texts reproduced every MIDI file byte for byte, and replaying
the files reproduced each WAV. Compared with vgain45 the recorded
versus rendered pitch correlation rose from 0.6125 to 0.6765 across
306 voiced words. Pitch spread rose from 128.70 to 150.09 cents
(reference 189.64). The raw text prediction spread was 137.80 cents.
The generated median pitch at phrase ends was still 72 cents above
the recording. Median voiced error was 107.07 cents with 1,846 of
2,224 frames comparable. There were two new gaps over 35 ms and 11
extended gaps. Spectral distance rose from 6.15 to 6.27 dB and median
absolute word duration error from 30 to 40 ms. Listening to 22-0070
still reveals a rushed delivery and artificial vowels. Retain gentle3
as a separate experiment. Its pitch tracking gains come with poorer
timing and spectral agreement.

### Pitch-dependent source timing

The wheel section of measure_word_pace.py integrates the MIDI wheel
through the same phase increments as playback. Within each aligned
word, subtract the equivalent full-rate source duration from the
elapsed time. Positive values mean the wheel stretched the interval.
The neutral error is a diagnostic on those fixed boundaries. It does
not simulate selecting new regions or realigning a new performance.
The register section groups words by predicted pitch relative to
214 Hz before measuring the render.

On 509 development words the gentle3 wheel changed the median absolute
interval by 10.97 ms and the 90th percentile by 38.32 ms. The largest
absolute difference was 94.29 ms. The mean absolute word error was
46.37 ms versus 45.52 ms for neutral source intervals. Other sources
of timing error dominate.

Start with gentle3. Set bend_timing in a separate phrase model to 0.5
or 1.0 to request half or all of the estimated source duration change
before region selection and vowel sustain. The estimate uses the word
pitch prediction and the selected patch bend range. No reference audio
enters this calculation. The half and full settings yielded mean absolute
errors of 46.25 and 46.78 ms. Full compensation introduced four gaps
over 35 ms versus two in the baseline.

The original 239 high-register words averaged 27.28 ms short while
the other 270 averaged 2 ms long. The high_word_ms option preserves
the lower word targets and requests additional duration for predicted
pitches above the centre. The added time rises linearly up to two
semitones, capped at 20 percent of the word target. This affects
only MIDI generation. The compiler still schedules all joins using
the final pitch wheel curve.

At bend_timing 0.5 the following results used a fresh alignment batch.
The onset column is the median absolute error relative to the first word
of each passage. The duration column is the mean absolute word error.

| high_word_ms | Notes | Onset (ms) | Duration (ms) | Mel distance (dB) | New gaps over 35 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline without compensation | 1,416 | 280 | 46.29 | 6.46 | 2 |
| 20 | 1,428 | 240 | 46.76 | 6.51 | 2 |
| 40 | 1,439 | 230 | 46.99 | 6.56 | 3 |

Both experimental banks used 29,999,690 bytes. All attacks selected
their intended regions and no one-shot ended early. The 40 ms setting
reduced the mean high-word shortfall to 16.78 ms. In 06-0015 the
delivery still sounds hurried. Keep both settings experimental given
the larger spectral and duration errors. The reserved set was not
used to choose the compensation parameters.

The passages report in measure_word_pace.py splits accumulated timing
drift between aligned words and intervening gaps. Count a missed long
gap when the reference has at least 120 ms and playback at most 35 ms.
In development the baseline words were 6.06 s short in total and gaps
3.32 s short. Eleven missed long gaps accounted for 3.16 s of that gap
deficit, unchanged by either high-word setting. On the existing gentle3
reserved render the totals were 6.14 s and 2.48 s short respectively,
with 1.73 s missing across five long gaps. These are alignment-based
estimates. A misplaced boundary can affect both components.

### Unpunctuated phrase boundaries

Train and validate the experimental classifier using inventory chapters
only. Keep both output files local.

```sh
python3 sounds/speech/phrase_break.py "$work/four-books" "$work/phrase-break.json"
python3 sounds/speech/phrase_break.py "$work/four-books" "$work/multibreak.json" --all-books
```

Use five folds grouped by track number modulo five. Evaluate both fits
on excluded Frankenstein inventory tracks. The classifier uses the four
surrounding words, lexical categories, suffixes, length and approximate
syllable counts. It needs two words on either side in the same original
clause. Aligned neighbours separated by 120 to 1,000 ms form the positive
class. Ignore gaps over one second. Score with the same quantized logistic
weights used during compilation.

There were 518 positives in 37,992 eligible Frankenstein boundaries.
At a threshold of 0.5 the single-book model found 15 of them and added
9 false positives. Pooling 116,113 boundaries across four books found
13 and added 19 false positives. A separate clause diagnostic ranks
clauses by one minus the product of the complements of the individual
scores. At a threshold of 0.6 the single-book fit selected 92 of 7,114
fully aligned clauses. Of these, 76 contained a long pause somewhere,
but only 44 had one at the highest scoring location. Do not insert
silence based on this score.

For an optional timing experiment, make fresh copies of the gentle3
phrase model. Store the single-book JSON object under phrase_break
and add ms to that object with values 150 and 300 respectively.
Serialize integral top-level float coefficients as integers and use
compact JSON separators. Both banks measured 29,999,370 bytes.
For each score above 0.02, multiply the excess probability by ms and
distribute this time between the two preceding words (72 percent on
the nearest). Limit accumulated lengthening to 24 percent per word.
This changes sample selection and sustain decisions only.

Across 509 development words the two models reduced median onset
error from 280 to 270 ms. Word duration error stayed at 30 ms.
Spectral distance rose from 6.43 to 6.45 dB. The 150 and 300 ms
settings respectively measured 123.71 and 122.83 cents compared with
122.26 cents for gentle3. All 2,842 combined attacks reached their
intended samples with zero early releases. Both versions still missed
all eleven long pauses, including the audible breath after “oblivion”
in 06-0006. Keep this experiment disabled. No new reserved render was
used to select the model.

### Dependency parsing and pause placement

This is a separate compiler experiment. It is disabled in the normal
speech pipeline. It uses ufal.udpipe 1.4.0.1 with the local English EWT
[UDPipe model](https://github.com/jwijffels/udpipe.models.ud.2.5/blob/master/inst/udpipe-ud-2.5-191206/english-ewt-ud-2.5-191206.udpipe)
(SHA-256 784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957).
The parser takes pretokenized words, so the dependency heads map directly
to the pronunciation indices. Keep the external model local.

```sh
grammar="$work/tooling/grammar/english.udpipe"
python3 sounds/speech/clause_syntax.py "$grammar" "$work/grammar-fit.json" \
    --train "$work/four-books"
python3 sounds/speech/clause_syntax.py "$grammar" "$work/grammar-fit.json" \
    < passages.txt > phrased.txt
```

Use one complete text passage per line. The output is normalized text
with at most one additional comma per clause. Use it as input to the
ordinary text compiler. Preserve the original labels for alignment.
Neither analysis nor synthesis needs an audio reference at inference.

The model adds dependency crossings, subtree edges, grammatical
relations and parts of speech to the lexical features. It ranks clauses
at the same 0.6 threshold as the lexical experiment. A second conditional
logistic model compares positions within clauses known to contain a
pause during training. Each paused clause contributes total weight one.
At inference the second model sees only the text. Chapter-based validation
selected 104 of 7,114 fully aligned clauses. Of those 104, 80 contained
a long pause. The highest individual boundary probability found 50 exact
locations. Ranking within each clause found 56.

In the 18 development passages the new punctuation changed three MIDI
files. In 06-0083 the gap before “served” increased from 0 to 440 ms
(reference 410 ms). Listening confirmed the improved separation between
the subject and verb. The gaps before “where” in 06-0006 and “before”
in 06-0080 were 430 and 420 ms. Neither exists in the recording.
Missing long gaps decreased from 11 to 10 but new gaps over 35 ms rose
from two to four. Median word onset error stayed at 270 ms. Spectral
distance increased from 6.43 to 6.48 dB and pitch error from 122.26
to 122.83 cents. Keep the automatic commas off.

Recompilation and MIDI replay reproduced all 18 MIDI files and WAVs
byte for byte. All 1,422 attacks selected their expected regions and
no one-shot ended early. The gentle3 playback bank remains 29,999,654
bytes. The external grammar model (16,309,608 bytes) and fitted
coefficients (839 bytes) reside only on the compilation host. Including
these files in the bank would exceed the V1 limit. Parsing and scoring
took 824 ms across the 18 passages, including 638 ms for the slowest
call with lazy imports. The line-oriented experiment has no live latency
qualification. It has not been run on the reserved passages.

### Preparing samples for repeated pitch bends

Use bend_envelope.py to prepare a new bank offline. Use the inventory
manifest only. The original bank, inventory and correction profiles
are unnecessary for replay.

```sh
OPENBLAS_NUM_THREADS=1 python3 sounds/speech/bend_envelope.py \
    "$work/four-books" "$work/gentle3" "$work/counter100" --depth 1
python3 sounds/speech/measure_bend_spectrum.py \
    "$work/gentle3" "$work/v1-evaluation/gentle3" python
python3 sounds/speech/measure_bend_spectrum.py \
    "$work/counter100" "$work/v1-evaluation/gentle3" python
python3 sounds/speech/measure_bend_spectrum.py \
    "$work/counter100" "$work/v1-evaluation/counter100" python
```

The compiler predicts the first wheel curve before audio feedback for
3,939 inventory texts with known pronunciations. Average cents at each
position in a one-shot, adding three neutral observations per region
to shrink estimates for rare notes. The run covered 247,764 notes in
2,701 regions. When a region usually plays faster, pre-emphasize the
lower frequencies that move up into its original spectral peaks. Reverse
the correction for slower playback. The preparation step smooths power
over frequency, limits adjustments to 8 dB, normalizes frame energy,
preserves FFT phase and tapers the adjustment near the original cuts.
Keep looped and inhalation samples unchanged. At full depth 2,696 PCM
regions changed. Both rates retained their original frame counts, keys,
anchors and storage layout. The build checks all endpoint polarities.

The diagnostic compares level-centred mel spectra at the midpoints of
aligned vowels lasting at least 60 ms in both clips. Each pair of values
reports a neutral-speed diagnostic followed by the performed speed.
The neutral replay maps all note, gate and CC2 times onto the integrated
source phase before removing the bends. This preserves the source
positions approximately. The neutral version changes pitch and duration,
so it is only a diagnostic. The down and up groups require at least
100 cents of mean transposition in the window. The centre group uses
less than 50 cents in either direction. The smoothed envelope metric
uses a Gaussian width of 1.25 mel bands.

With fixed gentle3 MIDI and fixed alignments, the following values
measure performed vowel-centre spectral error in dB.

| Data | Vowels | Bank | All | Down | Centre | Up |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Development | 338 | gentle3 | 5.823 | 6.304 | 5.119 | 6.643 |
| Development | 338 | counter65 | 5.699 | 5.921 | 5.129 | 6.600 |
| Development | 338 | counter100 | 5.631 | 5.848 | 5.136 | 6.482 |
| Reserved | 216 | gentle3 | 5.585 | 6.438 | 5.047 | 6.088 |
| Reserved | 216 | counter100 | 5.518 | 5.756 | 5.013 | 5.966 |

After recompiling from text with counter100 the development word
distance fell from 6.43 to 6.38 dB. The reserved median fell from 6.27
to 6.24 dB across 314 words. Median voiced pitch error increased from
107.07 to 107.56 cents with 1,851 of 2,224 frames comparable. The word
pitch correlation fell from 0.6765 to 0.6552. The median absolute word
duration error remained 40 ms. Three new gaps exceeded 35 ms compared
with two previously. All 826 addresses matched, no one-shot ended early
and the 12 saved performances reproduced their WAVs byte for byte.
Storage remained 29,999,654 bytes. In 13-0039 “I feel” still sounds
rushed and the sustained vowels lack the natural variation of the
recording. Keep counter100 as an experiment.

### Phase search across storage rates

The counter100 search skipped a pair whenever either sample used 22,050 Hz
storage. With `mixed_phase` enabled, each note now uses the same accumulated
phase as MIDI playback at its storage rate. Anchor offsets stay in 44,100 Hz
frames until conversion to stored sample positions. The onset search keeps
the shared pitch wheel, sample selection and Note Off times intact.

Set `mixed_phase` to true and `phase_motion` to 5 in the counter100 phrase
model to reproduce motion5. For each candidate trigger, measure three
overlapping four-period windows. Penalize weak autocorrelation and rapid
period changes. The optional `glide_ms` setting smooths the wheel correction
near zone boundaries and reapplies the sample selection limits. It defaults
to zero. Both procedures affect text-to-MIDI compilation only.

Run the following on a development folder containing MIDI, WAV and aligned
TextGrid files. The output gives the median and 90th percentile for each
metric. The control window lies 25 ms away in the same aligned vowel.
Only pairs with five valid F0 estimates in both windows contribute.

```sh
python3 sounds/speech/measure_join_motion.py \
    "$work/v1-development-periodmotion" "$work/motion5" motion5
```

Of 489 vowel joins in 18 development passages, 112 included a reduced-rate
sample. In counter100, 202 paired measurements gave a median maximum
5 ms pitch step of 25.57 cents at joins and 10.67 cents nearby. The
corresponding level changes were 0.48 and 0.32 dB. The table uses a separate
comparison across the same 195 sustained vowels with valid pitch in all
five renders below and the earlier vplace control. The step column gives
the 90th percentile of the largest 5 ms step in each 40 ms span.

| Render | Step (cents) | Word distance (dB) | Voiced pitch error (cents) |
| --- | ---: | ---: | ---: |
| Recording | 38.34 | 0 | 0 |
| counter100 | 59.63 | 6.38 | 121.11 |
| mixed rates and 6 ms glide | 53.97 | 6.36 | 123.71 |
| motion5 | 51.58 | 6.36 | 121.11 |
| motion5 and 6 ms glide | 50.92 | 6.38 | 124.60 |

Select motion5 for the reserved comparison. The glide added pitch error.
The mixed-rate change alone increased the 90th percentile at joins from
73.47 to 79.63 cents on separately aligned subsets. In 06-0011 the pause
after “discovery” still lasts 350 ms against 80 ms in the recording.
Streaming motion5 compiled 190 seconds of speech in 14.06 seconds across
60 blocks. The slowest block took 674 ms and the largest ratio of compile
time to block duration was 0.121. This measures throughput on one host.

On the 12 reserved passages (314 words), motion5 measured 6.18 dB,
107.90 cents and 35 ms. F0 coverage was 1,866 of 2,224 frames (83.90%).
Three new gaps exceeded 35 ms and twelve existing gaps lengthened by
more than 35 ms. On the 135 voiced vowels shared with counter100, the
90th percentile of maximum pitch step fell from 43.02 to 39.75 cents
(recording 30.71). The median rose from 12.45 to 13.08 cents (recording
10.79). All 826 sample addresses matched, no one-shot ended early, and
all 12 MIDI replays reproduced the WAV files byte for byte. The playback
footprint was 29,999,703 bytes. The initial numeric medians pass. The
listening criterion remains open, particularly the short “I feel” and
missing emphasis in 13-0039. No firmware qualification yet.

### Moving the parallel resonance

The speech player accepts CC80 and CC81 for Filter 2 cutoff and resonance
when the tuned bank has a parallel BP12 patch. See
`doc/dsp56371/midi/fixed_controller_value_domains.txt`. At an edit the
player reconstructs filter state from the preceding two input and output
samples. The floating-point approximation and controller ramp assumptions
from the fixed filter experiment still apply.

For the sweep experiments start with motion5 and omit the unused build
report field `diphones_not_stored` from bank.json. Set `parallel_bp12` to
[84,18]. Use the inventory profiles from speech_filter.py, set `sweep`
to true in the phrase model and set `balance_depth` to 16 or 32. At each
10 ms step the compiler considers 12 cutoff values, two resonance settings
and three mix levels. Its path cost combines predicted vowel spectrum error
and a penalty for moving an audible resonance. Setting `sweep` to "held"
instead freezes the coefficients until the balance has been dry for 30 ms.

All 509 development words used the same notes, bends and breath messages.
Using motion5 word boundaries for all renders gives the following results.

| Variant | Added CC events | Median word distance (dB) | Mean change (dB) |
| --- | ---: | ---: | ---: |
| motion5 | 0 | 6.3635 | 0 |
| sweep16 | 6003 | 6.4003 | +0.0220 |
| sweep32 | 6878 | 6.4622 | +0.0707 |
| heldbp16 | 3694 | 6.3957 | +0.0250 |

In 338 aligned vowel centres the mean normalized spectral error decreased
by 0.029 dB with sweep16. The mean level fell by 0.35 dB. The benefit
at vowel centres did not extend to whole words. The rhythm still sounds
mechanical in 06-0062. Leave the filter disabled for the timing work.

### Comma gap prediction

Run the following to produce the comma1 phrase model. Use the motion5 bank
and omit the unused `diphones_not_stored` report as above. The samples,
pitch controls and breath model are unchanged.

```sh
python3 sounds/speech/comma_duration.py "$work/four-books" "$work/motion5" \
    "$work/comma1/phrase-model.json"
```

The training set includes 12,913 comma boundaries where both adjacent
words matched the inventory transcript. The model shares the verified
training chapters of the comma attachment rules. With five folds split
by chapter, predicting the training median by word count gave 140.35 ms
mean absolute error. Conditioning on preceding text gave 138.33 ms.
Adding the first word after the comma gave 134.46 ms. The median error
fell from 110 to 104 ms. The streaming compiler waits for that word
within a line when the duration model is present.

In 29 aligned development boundaries, mean absolute gap error decreased
from 118.28 to 111.72 ms. The median stayed at 90 ms. After “discovery”
the predicted recording still has a 340 ms gap against the actual 80 ms.
The development word medians were 6.36 dB, 122.83 cents and 30 ms.
All 1,418 addresses matched. The compiler used 11.24 s over 60 blocks
scheduling 189.71 s of audio. The maximum observed block took 452 ms,
excluding time waiting for text. Storage was 29,997,819 bytes.

On the reserved 314 words, comma1 gave 6.18 dB, 108.92 cents and 40 ms
with 1,867 of 2,224 voiced frames comparable. The aligner found two new
pauses over 35 ms and nine extended ones. All 822 addresses matched and
all 12 MIDI files reproduced the corresponding Python audio byte for byte.
No one-shot was cut short.

Run `python3 sounds/speech/measure_comma.py "$work/v1-evaluation/motion5"`
and repeat for comma1. This compares aligned word boundaries with gaps
between speech notes, treating inhalation notes as part of a break.
A flag requests listening review when less than half of a MIDI break
over 100 ms overlaps the corresponding aligned pause.

In 13-0061 the motion5 alignment assigned a 380 ms break to the word
after “where”. MIDI gives a 299 ms interval before “where” between
Note Off and Note On. The recording and both synthesized clips audibly
pause before “where”. The difference in MIDI and acoustic durations
includes the sample edges. Across 22 comma boundaries the raw mean
absolute errors are 129.55 ms for motion5 and 115.45 ms for comma1.
Reassigning just that 380 ms break in a sensitivity check gives 112.27 ms
for motion5. The raw medians are 80 and 95 ms respectively. Preserve
the original alignments. Keep motion5 as the working baseline.

### Local sustain and recorded phone duration

The previous insertion policy could assign an entire word's timing
deficit to a single vowel. Use measure_stress.py to separate predicted
vowel length, aligned playback length and note gate overlap. The local
diagnostic reads cmudict.dict from the cmudict 1.1.1 Python distribution.
Only primary stress position is used. Require matching vowel counts and
agreement among dictionary entries of that length. Reject words whose
aligned vowel counts disagree and individual vowels whose labels differ.
The dictionary is diagnostic input only. The British pronunciations,
performance compiler and playback bank are independent of it.

```sh
python3 sounds/speech/measure_stress.py "$work/v1-development-periodmotion" \
    "$work/motion5" motion5 "$work/lexical-tools/cmudict/data/cmudict.dict" \
    --g2p english_uk_mfa
```

Each group reports means for original, prediction, playback and overlapping
gate in ms. The two absolute errors compare prediction and playback with
the original. In motion5, 42 held primary vowels averaged 132.86 ms in
the original, 125.30 ms in the text plan and 181.43 ms in the render.
The corresponding 117 primary vowels without a held note averaged
95.81, 90.14 and 87.35 ms. These observations do not support a uniform
increase in duration.

Set `local_gate_weight` to 1 in a separate copy of the motion5 phrase
model for local100. The compiler caps a held vowel in a multisyllabic
word at its local deficit plus 12 ms, allowing at least 28 ms for the
inserted segment. It never increases a gate. At weight 0.5 it applies
half of this reduction. No stress dictionary is needed at runtime.

The second experiment edits the recorded regions once during bank
construction. InventoryExpression collects per-phone duration requests
from text after sample selection. The 3,939 fully pronounced inventory
texts provided 216,998 observations over 2,407 regions. Use the same
inventory, sample order and pronunciation model for both steps.

```sh
python3 sounds/speech/region_duration.py "$work/four-books" "$work/motion5" \
    "$work/motion5-requested.json" --jobs 3
python3 sounds/speech/retime_regions.py "$work/four-books" "$work/local100" \
    "$work/motion5-requested.json" "$work/cycle70" --depth .7
```

For regions with four or more observations, compare the median target
with each source phone interval. Inside a phone with at least 9 ms of
error, search for two similar 8 ms windows separated by the requested
change within 3 ms. Penalize mismatched periods and amplitudes. A raised
cosine crossfade repeats or removes the interval. The outer 4 ms remain
untouched, preserving the existing zero crossings. Keep the original
recording coordinates as provenance. Move playback anchors with the
edited segment. The builder spends freed pages on frequently used
samples and drops the unused diphone report from playback metadata.
It modified 990 regions, including 519 longer and 469 shorter ones.
Two changed internally with no net frame change. All 125 looped nuclei
and their page offsets were left untouched.

| Bank | Local gate weight | Word distance (dB) | Matched duration ratio | Held primary vowel MAE (ms) |
| --- | ---: | ---: | ---: | ---: |
| motion5 | 0 | 6.36 | 0.9611 | 60.48 |
| local50 | 0.5 | 6.33 | 0.9518 | 48.10 |
| local100 | 1 | 6.30 | 0.9422 | 36.43 |
| cyclebase | 0 | 6.28 | 0.9586 | 59.14 |
| cyclehalf | 0.5 | 6.31 | 0.9498 | 46.76 |
| cycle70 | 1 | 6.26 | 0.9409 | 33.71 |

All rows use 509 development words. The cycle rows share edited samples
and have 34 or 35 matching held primary vowels. Sample selection changed
with the edited durations. In 06-0044 “talent” sounds less drawn out,
though the word itself now lasts 440 ms against 530 ms in the recording.

On the 12 reserved passages cycle70 measured 6.11 dB and 104.96 cents,
with 1,877 of 2,224 reference frames comparable. The median absolute word
duration error rose from 35 to 40 ms. Matched words cover 91.76% of the
original spoken time. Two new gaps exceeded 35 ms and eleven existing
gaps lengthened by over 35 ms. Mean absolute error across primary vowels
fell from 36.05 ms (81 matches) to 27.62 ms (80 matches). On 126 shared
sustained vowels median pitch curvature increased from 4.04 to 4.24 cents.
In 13-0039 “feel” still lasts only 210 ms against 630 ms in the original.

All 819 addresses matched with no early one-shot releases. Each saved
MIDI file reproduced its WAV byte for byte. The audited footprint was
29,995,893 bytes. Compiling 60 streaming blocks took 9.74 seconds for
187.11 seconds of scheduled audio, excluding text wait. The maximum
observed block took 367 ms. Retain cycle70 for further work alongside
motion5. The numeric V1 limits pass, but the listening criterion remains
open and this is still a Python playback experiment.

### Within-word prominence from inventory text

The optional accent model uses CMUdict 1.1.1 solely to identify the
primary vowel by ordinal position, applying the same ambiguity checks as
measure_stress.py. It keeps the existing British pronunciations. This
external dictionary is an input to text compilation like the UK dictionary.
It is not loaded when playing a MIDI file. Neither dictionary is included
in the playback footprint. Keep both local with their licenses.

Fit contrasts on the Frankenstein inventory tracks. The training pass
matches words to text, measures F0 and level at 15%, 50% and 85% of
each vowel, and subtracts each non-primary vowel from the primary vowel.
Both must be at least 35 ms long and voiced at their centres. The fit
retained 4,819 comparisons to preceding vowels and 11,668 to following
vowels. Median pitch and level differences at the centre were 77 cents
and 2.1 dB for preceding vowels, 275 cents and 4.5 dB for following
vowels. More specific groups condition on clause position and distance
in syllables. Repeating training produced byte-identical profiles.

```sh
dict="$work/lexical-tools/cmudict/data/cmudict.dict"
python3 sounds/speech/accent.py "$work/four-books" "$work/cycle70" \
    "$dict" "$work/accents.json"
python3 - "$work" "$dict" <<'PYTHON'
import json, sys
from pathlib import Path
root, dictionary = (Path(p).resolve() for p in sys.argv[1:])
base = root / "cycle70"
for name,pitch,level,gain in [
    ("accent85",.85,1.,0), ("accent140",1.4,1.7,0),
    ("follow65",.85,1.,.65), ("follow100",.85,1.,1.),
]:
    dest = root / name
    dest.mkdir()
    for f in ("units","prosody.json","pronunciation.dict","bank.json"):
        (dest/f).symlink_to(base/f)
    (dest/"stress.dict").symlink_to(dictionary)
    model = json.loads((base/"phrase-model.json").read_bytes())
    profile = json.loads((root/"accents.json").read_bytes())
    profile.update(pitch=pitch,level=level)
    if gain:
        profile["feedback"] = gain
    model["accent"] = profile
    (dest/"phrase-model.json").write_text(
        json.dumps(model,ensure_ascii=False,separators=(",",":")))
PYTHON
```

The compiler adjusts relative pitch and level at each knot while
preserving their word means. The follow variants estimate the remaining
contrast error from a provisional MIDI mix. Pitch correction uses the
warped analysis grid. Level correction uses the predicted CC2 envelope.
Both use a 70 ms cosine taper around each centre. At least two measurable
centres are required. The controls remain shared pitch wheel and CC2.

The following comparison keeps the same 149 vowel pairs across all
development renders, with 122 pairs jointly voiced at their centres.
Report the median primary-minus-other difference and the mean absolute
error of those differences. Whole-word spectral distance covers 509 words.

| Variant | Centre cents | Error (cents) | Centre dB | Error (dB) | Word distance (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 306.62 | 0 | 4.21 | 0 | 0 |
| cycle70 | 103.89 | 276.01 | 2.20 | 4.01 | 6.26 |
| accent85 | 195.81 | 234.63 | 2.88 | 3.66 | 6.28 |
| accent140 | 235.68 | 220.32 | 3.49 | 3.54 | 6.33 |
| follow65 | 211.59 | 224.81 | 3.45 | 3.44 | 6.34 |
| follow100 | 214.62 | 223.86 | 3.88 | 3.37 | 6.33 |

All four variants preserved the 1,405 development key and velocity
selections without premature releases. Streaming accent140 took 9.71 s
of compiler time for 186.88 s across 60 blocks. The slowest block took
395 ms. This excludes input wait, dictionary loading and device latency.

For an aligned comparison, list the recording first. The script uses
the intersection of word index, spelling, vowel count, both vowel
positions and both labels. The valid pitch subset can differ per knot.

```sh
out="$work/v1-evaluation"
python3 sounds/speech/measure_accent.py "$dict" \
    --entry "$out/cycle70" original --entry "$out/cycle70" python \
    --entry "$out/accent140" python --entry "$out/follow100" python
```

Add `--pairs new-file.csv` to export the individual contrasts. The
reserved run shared 66 vowel pairs, with 58 jointly voiced at the centre.
The recording had a median centre contrast of 180.42 cents and 3.78 dB.

| Variant | Centre cents | Error (cents) | Centre dB | Error (dB) | Word distance (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| cycle70 | 82.24 | 153.29 | 2.52 | 3.75 | 6.11 |
| accent140 | 164.81 | 149.72 | 3.48 | 3.58 | 6.13 |
| follow100 | 142.06 | 137.73 | 3.30 | 3.34 | 6.12 |

On the last two vowels of “expected” in 22-0030, follow100 increased
the contrast from 55 to 273 cents against 315 cents in the recording.
The effect is excessive in “innocent” in 13-0039. Between the first
and third vowels the contrast rose from 169 to 393 cents against only
15 cents in the recording. In 131 shared sustained vowels the 90th
percentile of the largest 5 ms pitch step rose from 38.26 to 41.88 cents.

Both new variants measured 104.96 cents and 40 ms across the 12 reserved
passages. F0 coverage was 1,855 of 2,224 frames for accent140 and 1,863
for follow100. Each alignment flagged three new pauses over 35 ms and
twelve extended pauses. The 13-0061 alignment again placed the break
after “where”. Listening and a 299 ms MIDI gap place it before “where”.
Keep the uncorrected measurements. Both versions selected all 819
addresses correctly with no early releases. All 24 MIDI replays matched
their corresponding WAVs byte for byte.

The playback footprints were 29,996,606 and 29,996,622 bytes respectively.
Streaming follow100 took 9.90 s for 186.96 s over 60 blocks, with a
maximum of 401 ms per block. The new variants improve some local accents.
Whole-word timing remains short and the output is audibly synthetic.
Keep them experimental.

### Word-initial aspiration

Preserve the initial aspiration mark of the preferred UK pronunciation
before normalizing phone labels. For example, “peace” and “species” can
share the same normalized /p/ to /iː/ transition while requiring different
releases. Select the alternate during planning, before computing duration
and pitch. Playback uses ordinary sample addresses, pitch bend and CC2.
The parallel bandpass remains disabled.

```sh
python3 sounds/speech/stop_usage.py "$work/four-books" "$work/follow100" \
    "$work/aspiration-usage.json" --jobs 3
python3 sounds/speech/stop_bank.py "$work/four-books" "$work/follow100" \
    "$work/aspiration-usage.json" "$work/initialair" --word-only
# After rendering and aligning both banks on the same text
out="$work/v1-evaluation"
python3 sounds/speech/measure_stops.py \
    --entry "$out/follow100" python "$work/follow100" \
    --entry "$out/initialair" python "$work/initialair" \
    --csv "$out/initialair/result/stop-activity.csv"
```

The inventory scan covered 3,939 clips with complete pronunciations.
The word-only build replaces 22 spare addresses with aspirated releases
recorded at word boundaries. The diagnostic counts complete 5 ms windows
above 2.3 kHz with power within 30 dB of the following vowel centre or
higher. Alignment errors and background noise affect this proxy for
aspiration. It does not measure voice onset time.

Across 32 development passages, 16 of 73 matched initial stops used
the new samples. For those 16, mean absolute activity error fell from
26.25 to 23.13 ms while mean word spectral distance rose from 6.84 to
7.05 dB. The release of “poverty” still measured only 5 ms against 60 ms.
Keep this bank experimental.

The twelve reserved passages yielded 15 matched initial stops and four
substitutions. Mean absolute activity error fell from 31.33 to 28.00 ms.
In “peace” the activity increased from 25 to 40 ms against 65 ms recorded.
The /p/ sounds clearer. The overall medians remained 6.12 dB, 104.96 cents
and 40 ms across 314 matched words with 1,866 of 2,224 reference voiced
frames comparable. The alignments flagged three new gaps and twelve
extended gaps over 35 ms. All 819 addresses were correct, no sample
ended early and all twelve MIDI replays matched the Python WAVs exactly.
The playback footprint was 29,894,632 bytes. The streaming benchmark
compiled 186.95 s in 10.57 s over 60 blocks, taking up to 424 ms per block.
These checks cover Python playback only.

### Coupled breath and filter control on releases

Fit the last 40 ms of the release with a 5 ms safety margin before
the aligned vowel. The target is the inventory median per stop of three
band powers relative to vowel-centre power (500–2300, 2300–4000 and
4000–7200 Hz). Search a fixed BP12 at cutoff 100 and resonance 18,
varying oscillator balance and breath gain together. Store the result
per sample. At compile time apply the gesture on the warped MIDI clock,
preserve intermediate breath changes and restore the current CC2 curve
at the end. Filtering and gain ramps remain Python approximations.

```sh
python3 sounds/speech/stop_control.py "$work/four-books" "$work/initialair" "$work/airbp"
# Render both banks on the same development texts before comparing.
python3 sounds/speech/measure_stop_control.py "$work" initialair airbp \
    "$work/v1-development-airbp/detail"
```

The comparison requires identical note events, pitch bends and frame
counts, checks replay of both endpoints and reuses initialair word and
phone boundaries. The middle two variants isolate one controller at a
time from the joint fit. Only 16 words changed in the 32 development
passages. The following means cover those words.

| Controls | Activity error (ms) | Stop distance (dB) | Vowel distance (dB) |
| --- | ---: | ---: | ---: |
| Baseline | 23.13 | 5.975 | 5.827 |
| CC2 | 21.56 | 5.994 | 5.826 |
| CC53 | 23.13 | 5.944 | 5.831 |
| Both | 20.63 | 5.960 | 5.831 |

The joint fit reduced mean whole-word distance by just 0.00017 dB.
Three words improved by over 0.01 dB and three worsened by over 0.01 dB.
All 2,632 MIDI addresses were correct. The footprint was 29,895,202 bytes.
Keep the gesture experimental. In 06-0006 the audible timing deficit
dominates the small change in “poverty”. Across all 32 baseline passages,
29 ended early relative to their first aligned word. The aggregate shortfall
was 21.12 s, comprising 14.15 s inside words and 6.97 s between them.

### Timing of longer words inside a clause

Run measure_word_pace.py on the 32 development passages using the
initialair bank. Group words by planned duration before sample selection
and report clause endings separately. Positive values below mean longer
than the reference. Inner60 uses exactly the same text plan.

| Plan | Words | Plan bias (ms) | Initialair bias (ms) | Inner60 bias (ms) |
| --- | ---: | ---: | ---: | ---: |
| Below 200 ms | 438 | -7.66 | 0.53 | 1.48 |
| 200 to below 500 ms | 284 | -16.31 | -34.58 | -14.82 |
| 500 ms and above | 99 | 4.66 | -29.80 | -18.08 |
| Clause ending | 115 | -1.66 | -14.00 | -12.70 |

For inner35 and inner60, set `interior_ms` in a fresh copy of initialair's
phrase-model.json to 35 and 60 respectively. This adds a source duration
allowance before unit selection and MIDI gate planning. Ramp the allowance
from zero at 160 ms to full at 260 ms, capped at 20 percent of the word
plan. Exclude the last word of each clause. Keep silence and pitch targets
unchanged. Neighbouring words can share a sample and move together.

| Development bank | Total word drift (s) | Median absolute onset error (ms) | Word distance (dB) | Held notes |
| --- | ---: | ---: | ---: | ---: |
| initialair | -14.15 | 310 | 6.27 | 184 |
| inner35 | -9.96 | 260 | 6.33 | 244 |
| inner60 | -6.81 | 230 | 6.31 | 285 |

All three versions missed 17 long pauses. The 35 and 60 ms runs
selected all 2,700 and 2,752 addresses respectively with no early
releases. Choose inner60 for the reserved comparison on the basis of
onset timing. The mean absolute word duration error barely changed
from 45.74 to 45.63 ms.

Across the twelve reserved passages (314 words), inner60 reduced median
absolute word onset error from 270 to 230 ms. Total word drift improved
from -7.67 to -5.69 s. Median absolute word duration error stayed at
40 ms and the 90th percentile fell from 130 to 120 ms. Median distance
rose from 6.12 to 6.17 dB and median pitch error from 104.96 to 106.24
cents, with 1,875 of 2,224 voiced frames comparable. Two new gaps and
eleven extended gaps exceeded 35 ms. Five long gaps were missed. The
impulse detector flagged 67 nonperiodic candidates versus 50 recorded.
These flags require review. In 13-0039 “feel” still sounds rushed
(310 ms versus 630 ms) and the expressive contrast is weak.

All twelve MIDI replays reproduced the corresponding Python WAVs byte
for byte. All 851 addresses were correct with no premature releases.
The bank measured 29,894,649 bytes. The listening goal remains open.

### Loop returns and sustained vowel exits

Use measure_returns.py to integrate the pitch wheel for each storage
rate and map isolated impulse flags to the nearest attack, end, gate
or loop return. Proximity alone cannot identify the cause of an impulse.
The 32 inner60 passages produced 237 nonperiodic flags. Only 11 were
within half a millisecond of a marker, two of them near loop returns.

```sh
python3 sounds/speech/loop_blend.py "$work/inner60" "$work/return8"
run="$work/v1-development-inner60"
python3 sounds/speech/measure_returns.py "$work/inner60" "$run" inner60 \
    --csv "$run/result/impulses.csv"
```

Return8 blends the final 1.5 ms before each wrap into the original
lead-in of the return point. Its final eight samples reproduce the
neighbourhood needed by the interpolator. All 125 loops retained
their endpoints and storage allocation. To isolate the effect, replay
the inner60 MIDI files with return8 and score using the original inner60
alignments. This fixed8 run and the separately recompiled return8 run
both produced 237 flags, again two near returns. Recompilation changed
all 32 MIDI files because the feedback analysis uses the edited samples.

The following values are 99th percentiles of peak absolute second
differences in normalized output PCM. Use a narrow window of ±0.125 ms
and a wider one of ±2 ms to detect displacement of a peak. Exclude
windows with wide peak below 0.001.

| Run | Returns | Narrow | Wide |
| --- | ---: | ---: | ---: |
| inner60 | 1741 | 0.06896 | 0.12907 |
| fixed8 | 1741 | 0.06782 | 0.12905 |
| return8 | 1733 | 0.07002 | 0.12456 |

Listening to the “every day” transition in 06-0080 revealed a pitch
excursion in all three variants. Keep the unmodified inner60 samples
for the next experiment. Set `sustain_pitch_weight` to 1.2 in a separate
copy of the inner60 phrase model for nearpitch. Rank admissible held
vowels by adding a penalty proportional to the mean excess distance of
their two endpoint pitches from the predicted word pitch, in semitones
outside the catalogue's 45 cent onset allowance. Preserve the original
join acceptance threshold before adding this penalty.

```sh
python3 sounds/speech/measure_sustain.py \
    --entry "$work/v1-development-inner60" "$work/inner60" inner60 \
    --entry "$work/v1-development-nearpitch" "$work/nearpitch" nearpitch
```

Pair the left and right sample names, vowel and occurrence within a
passage. Measure the range of MIDI pitch bend and estimated fundamental
frequency over ±20 ms around the following note onset. Require voiced
estimates at all nine time points in both versions for the acoustic
comparison. Of 285 holds per run, 278 matched by context. The selected
sample changed for 53 of them. Across these 53, mean wheel range fell
from 176.74 to 158.38 cents and mean periodicity rose from 0.835 to
0.882. The 29 jointly voiced changed holds averaged 95.91 versus 73.15
cents of acoustic movement. Across all 200 jointly voiced matches the
change was 77.60 to 74.81 cents. The word “day” improved from 193.47 to
77.27 cents but still sounds uneven. Nearpitch produced 239 flags,
selected all 2,752 expected addresses and had no early releases.

The reserved comparison matched 77 of 78 holds in each performance.
Mean acoustic range fell from 77.85 to 76.98 cents across 64 jointly
voiced holds. Thirteen samples changed, with only nine jointly voiced
(90.58 to 83.94 cents). This is weak evidence of a general improvement.
Across 314 words the median spectral distance fell from 6.17 to 6.12 dB.
Pitch and duration medians stayed at 106.24 cents and 40 ms. Comparable
voiced frames fell from 1,875 to 1,854 out of 2,224. New gaps over 35 ms
rose from two to three and extended gaps from eleven to twelve. There
were 66 nonperiodic impulse flags, one near a loop return. All 851 MIDI
addresses were correct, with no early releases. Twelve MIDI replays
matched their Python WAVs byte for byte. Playback requires 29,894,676
bytes. Keep nearpitch experimental pending listening improvements.

### Pitch correction around catalogue selection

Make copies of nearpitch with one additional phrase-model setting per
experiment. All use the same recorded regions. The compiler alone
computes the corrections, and playback requires only the resulting MIDI.

* Set `wheel_cents_per_ms` to 10 or 5 for slew10 and slew5. Compute the
  lower and upper slope-limited envelopes on the source timeline. Bound
  their midpoint by a slope-limited envelope of the original magnitude.
  This retains the attack restrictions and final reset.
* Set `voice_smoothing` to 8 or 24 for flow8 and flow24. The provisional
  render supplies pitch estimates at the warped controller knots.
  Approximate the effect of a wheel change on the pitch estimator with
  a Gaussian of width 1.25 control steps and average adjacent intervals.
  Minimize squared distance to the proposed wheel correction plus the
  weighted squared first differences of predicted pitch. Exclude steps
  across missing estimates or jumps of 180 cents and above. Project each
  of 18 gradient updates onto the controller and sample selection bounds.
  This uses the existing pitch feedback pass.

Compare every transition with voiced sample endpoints using the same two
neighbouring files and occurrence number. Measure pitch over 40 ms around
the incoming attack. Also compare aligned vowel centres against Cori.

```sh
python3 sounds/speech/measure_sustain.py --all-voiced \
    --entry "$work/v1-development-nearpitch" "$work/nearpitch" nearpitch \
    --entry "$work/v1-development-flow8" "$work/flow8" flow8 \
    --entry "$work/v1-development-flow24" "$work/flow24" flow24
python3 sounds/speech/measure_continuity.py "$work/v1-evaluation/nearpitch" python \
    --compare "$work/v1-evaluation/flow24" python
```

In 32 development passages, all four variants reached 2,752 expected
addresses without early releases. The mean of the largest wheel steps
at 1,502 joins decreased from 75.94 to 36.70 and 19.51 cents for slew10
and slew5. The 1,041 jointly measurable acoustic ranges increased from
83.49 to 85.96 and 87.52 cents. For the separate comparison of nearpitch,
flow8 and flow24, 1,066 jointly measurable ranges averaged 84.93, 81.18
and 80.42 cents. Median largest pitch steps across 400 matched vowel
centres fell from 17.01 to 15.85 and 15.56 cents against 11.63 recorded.
The 90th percentiles were 52.71, 45.03 and 43.77 against 35.14 recorded.
Flow24 retained 6.30 dB median word distance, with pitch error increasing
from 123.71 to 124.60 cents. Choose flow24 for the reserved comparison.

Across 337 jointly voiced transitions in the twelve reserved passages,
mean acoustic range fell from 82.37 to 78.21 cents. Among 138 matched
vowel centres the 90th percentile largest pitch step fell from 44.77
to 40.26 cents against 28.69 recorded. Pitch curvature remained elevated
and the word melody correlation decreased from 0.668 to 0.662. The 314
matched words yielded medians of 6.14 dB, 104.96 cents and 40 ms, with
1,875 of 2,224 reference voiced frames covered. Three new and twelve
extended gaps exceeded 35 ms. Six long gaps were missed. The detector
reported 70 impulse candidates. The phrase “many leagues” in 22-0056
still sounds mechanical. The playback footprint was 29,894,697 bytes.
All 851 addresses matched without early releases and all twelve MIDI
replays reproduced the Python renders byte for byte. Streaming compiled
191.23 s over 60 blocks in 10.66 s, with a maximum block time of 388 ms.

```sh
python3 sounds/speech/measure_wire.py "$work/flow24" "$work/v1-evaluation/flow24/"*.mid
```

The serial transport diagnostic queues only the speech channel, with
three bytes per message, ten bits per byte and 31,250 bits per second.
It excludes setup traffic, other parts, device processing and the fixed
0.96 ms transmission time common to every message. Of 30,349 messages,
1,580 waited over half a millisecond, including 67 of 851 attacks.
The 99th percentile attack wait was 0.892 ms and the maximum 1.467 ms.
The queued Python replay retained sample selection and did not truncate
one-shots. Emulator timing and sound remain unverified.

### Context-dependent vowel dynamics

Two experiments change CC2 after pitch and sample selection. Keep all
files of flow24 and make a separate phrase-model.json for each variant.
First, set `breath.syllable_depth` to 0.3 and 0.6 for stress30 and stress60.
The compiler tracks the local level relative to nearby speech over 160 ms,
reducing the effect in quiet regions and where energy above 1.6 kHz
dominates. On 718 development word boundaries the original mean level
span was 14.11 dB. Expansion raised the synthetic span from 13.11 to
14.00 and 14.84 dB. Mean absolute error of the individual shapes rose
from 2.88 to 2.93 and 3.05 dB. Leave expansion off.

Instead, fit context-dependent targets for the existing breath controller.

```sh
python3 sounds/speech/context_energy.py "$work/four-books" "$work/flow24" \
    "$work/context-levels.json"
python3 - "$work" <<'PYTHON'
import json,sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
src = root/"flow24"
for name,strength in (("vocal65",.65),("vocal100",1.0)):
    dest = root/name
    dest.mkdir()
    for file in src.iterdir():
        if file.name!="phrase-model.json":
            (dest/file.name).symlink_to(file)
    model = json.loads((src/"phrase-model.json").read_bytes())
    model["breath"].update(strength=strength,context_levels=json.loads(
        (root/"context-levels.json").read_bytes()))
    (dest/"phrase-model.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
PYTHON
```

The fit used 71,756 inventory vowels from the 1818 reading, excluding
the reserved chapters. Normalize each clip to the median vowel centre
and fit the levels at 15, 50 and 85 percent of the vowel. Three weighted
ridge regression iterations reduce the influence of large errors. The
1,648 retained features include adjacent phones, the word, stress and
clause position. Quantized weights take 32,287 bytes. During compilation
the estimated vowel duration comes from the selected samples and gates.
The independent accent contrast feedback remains active.

Both diagnostics reuse baseline alignments and require identical notes,
pitch bends, non-breath controllers, reference PCM and render lengths.
The link diagnostic pairs adjacent words by index, spelling and phone
class, with both words at least 40 ms and gaps up to 15 ms. Compare
seven 24 ms RMS windows spaced 10 ms apart, removing the local mean.

```sh
out="$work/v1-evaluation"
python3 sounds/speech/measure_vowel_energy.py "$out/flow24" python \
    --compare "$out/vocal100" python
python3 sounds/speech/measure_links.py --entry "$out/flow24" python \
    --entry "$out/vocal100" python
```

| Development model | CC2 events | Median vowel error (dB) | Median slope error (dB) | Mean link error (dB) |
| --- | ---: | ---: | ---: | ---: |
| flow24 | 17234 | 2.117 | 2.367 | 2.877 |
| vocal65 | 18322 | 1.980 | 2.267 | 2.882 |
| vocal100 | 19563 | 1.922 | 2.177 | 2.890 |

The comparison covered 1,021 matched vowels. All four experimental runs
selected 2,752 correct addresses without early releases. Choose vocal100
for the reserved run based on the vowel measurements. For 326 of 354
eligible reserved vowels the median error dropped from 2.185 to 1.960 dB
and the median slope error from 2.294 to 2.022 dB. Across 254 word
boundaries, mean error increased from 3.102 to 3.108 dB. The phrase
“many leagues” still sounds mechanical.

On 314 words, medians were 6.11 dB, 104.96 cents and 40 ms with 1,875
of 2,224 voiced frames comparable. Three new and twelve extended gaps
exceeded 35 ms. There were 68 impulse candidates. All twelve MIDI
replays matched the Python output byte for byte. All 851 addresses were
correct, with no early releases. The serial transport simulation yielded
0.903 ms p99 additional delay at note attacks. The playback footprint
was 29,927,001 bytes.

Under concurrent host load two nice +12 compiler runs took 22.13 s and
26.50 s to prepare 191.23 s of speech. The slowest block in the latter
took 3.29 s, exceeding its own scheduled duration. At normal priority,
the same 60 blocks took 19.20 s, the first 147 ms and the slowest 781 ms.
The minimum cumulative margin including 450 ms preroll was 303 ms for
pre-supplied text. These times exclude interpreter and bank startup.
A positive average throughput does not guarantee live deadlines.

### Preserving word boundaries inside recordings

Count requests with the vocal100 planner. Of 6,490 inventory texts, 3,939
had known pronunciations throughout. In 94,058 word transitions, only
4,450 had both adjacent phones entirely inside the same recording.
Another 3,328 could have used an existing longer take. Mine four-phone
recordings across frequent missing transitions and replace 100 regions.
Preserve the last ordinary recording of each diphone even if an aspirated
variant also exists. The latter is unavailable for ordinary selection.

```sh
python3 sounds/speech/link_usage.py "$work/four-books" "$work/vocal100" \
    "$work/link-usage.json" --jobs 3
python3 sounds/speech/link_bank.py "$work/four-books" "$work/vocal100" \
    "$work/link-usage.json" "$work/clean4" --normalize --link-weight 4
```

Normalization fits phone and transition envelopes on inventory audio.
The planner rewards a take spanning both full boundary phones and protects
it during vowel extension. Use the same text-only evaluation and alignment
commands as above. With the pronunciation tools on PATH, compare paired
120 ms windows centred separately on each aligned boundary.

```sh
python3 sounds/speech/measure_connected.py \
    --entry "$work/v1-evaluation/vocal100" "$work/vocal100" python \
    --entry "$work/v1-evaluation/clean4" "$work/clean4" python \
    --csv "$work/paired-links.csv"
```

On 32 development passages the connected count rose from 42 to 80 of
821. Mean distance across 716 matched windows rose from 5.652 to
5.669 dB. The 35 newly connected windows improved from 6.023 to 5.936 dB.
An earlier unnormalized build measured 6.242 dB there but also lacked
two ordinary diphones. On all 936 words, median distance rose from
6.30 to 6.32 dB, pitch error fell from 124.60 to 122.83 cents and
duration error stayed at 30 ms.

On the twelve reserved passages, 26 of 273 transitions were connected,
up from ten. Mean distance fell from 5.733 to 5.712 dB across 251
matched windows and from 5.444 to 5.190 dB on the 15 newly connected
ones. The 314 words had medians of 6.10 dB, 103.39 cents and 35 ms.
Comparable voicing covered 1,878 of 2,224 frames. Three new pauses and
twelve extensions exceeded 35 ms. The impulse screen flagged 65
candidates. The gap after “know” lacks the reference breath in 13-0039.
“Feel” lasts 310 ms against 630 ms in the recording.

The bank uses 29,987,561 bytes and 2,880 addresses. All 848 attacks
selected the expected keys with no early releases. All twelve Python
MIDI replays matched byte for byte. The files use 23,437 pitch bends
and 6,011 CC2 messages with no filter gestures. Simulated serial MIDI
occupancy peaked at 30.02% averaged over a passage. Additional attack
delay reached 1.093 ms at p99 and 1.557 ms maximum. Hardware response
and perceptual equivalence remain unverified.

### Recovering word duration with existing MIDI gates

Copy clean4 and set `residual_gate` in phrase-model.json to 0.5 for
hold50 or 0.85 for hold85. Keep compact JSON separators. After local
vowel timing, leave 30 ms of slack in the estimated source duration
and add the weighted remaining deficit to an existing nucleus gate.
Cap the extension at 60 ms. No new notes are selected.

```sh
python3 sounds/speech/measure_holds.py \
    --entry "$work/v1-development-clean4" "$work/clean4" \
    --entry "$work/v1-development-hold50" "$work/hold50" \
    --entry "$work/v1-development-hold85" "$work/hold85"
```

Use the aligned word containing the baseline gate midpoint. Pool the
words where either variant extended a gate by more than 1 ms. Reject
comparisons with different sample sequences or reference intervals.

| Bank | Mean absolute error on 140 words (ms) | Mean distance on 140 words (dB) | Total word drift on 936 words (s) | Median absolute onset error (ms) |
| --- | ---: | ---: | ---: | ---: |
| clean4 | 69.21 | 7.675 | -6.36 | 230 |
| hold50 | 63.57 | 7.805 | -3.67 | 220 |
| hold85 | 62.71 | 7.929 | -2.12 | 230 |

All 2,756 attacks matched for each run. No one-shot ended early.
Loop returns rose from 1,789 to 2,076 and 2,217. The impulse detector
flagged 232, 236 and 232 candidates, including two, two and zero
within half a millisecond of a wrap. In clean4 case 06-0090 two flags
at 7.67993 and 7.70041 s fall inside units/1613.wav. Local bank PCM
windows of 240 frames at the integrated wheel positions had normalized
correlations of 0.976 and 0.984 with nearby inventory audio on track 16.
The flag at 7.71694 s falls within a sample overlap. Its origin remains
unresolved.

Select hold50 for comparison on the twelve reserved passages. On 31
affected words, mean absolute error fell from 53.55 to 49.35 ms but
mean distance rose from 7.409 to 7.630 dB. Across all 314 words the
medians were 6.11 dB, 104.96 cents and 40 ms. Pitch coverage was 1,881
of 2,224 frames. Three new gaps and twelve extensions exceeded 35 ms.
Six long gaps remained missing. Median absolute onset error rose from
240 to 255 ms. The “feel” duration in 13-0039 remained 310 ms.
Keep clean4 as the baseline.

All twelve MIDI replays reproduced the Python audio byte for byte.
All 848 attacks selected the expected addresses without early releases.
The playback footprint was 29,987,581 bytes. The simulated wire added
0.892 ms at p99 and 1.489 ms maximum to note attacks.

### Punctuation-dependent breath levels

Use measure_air.py to measure pause energy in Frankenstein inventory
chapters. A gap needs 240 ms and matching text on either side. Discard
50 ms on each side. Measure variance in 10 ms frames relative to the
80th percentile of clip levels and floor at -60 dB. Record the 90th
percentile and the 75th percentile within each of five consecutive
sections. This includes room noise and speech tails. It does not
identify individual inhalations.

```sh
python3 sounds/speech/measure_air.py "$work/four-books" "$work/clean4" \
    "$work/air-inventory.csv" --inventory
```

The median relative level was -51 dB in 897 qualifying full stops,
-39 dB for commas after five to seven words and -37 dB for commas
after at least eight words. Other punctuation measured -41 dB.
Copy clean4 into airprofile and add this field to phrase-model.json
with compact JSON separators. The three playback levels come from
the baseline development renders.

```json
{"phrased_air":{"stop":-51,"comma":-39,"long_comma":-37,"other":-41,"levels":{"units/2766.wav":-37,"units/2767.wav":-33,"units/2768.wav":-37}}}
```

Choose the longest complete one-shot with 12 ms clearance at both
edges, including after short clauses. Place it 5 percent into the
remaining slack. Use CC2 for attenuation and restore the underlying
curve at the end of the sample. The 32 development MIDI files and
renders matched the initial air12 implementation byte for byte.

```sh
python3 sounds/speech/measure_air.py "$work/v1-evaluation/clean4" \
    "$work/clean4" "$work/baseline-gaps.csv" --variant python
python3 sounds/speech/measure_air.py "$work/v1-evaluation/airprofile" \
    "$work/airprofile" "$work/current-gaps.csv" --variant python \
    --baseline "$work/baseline-gaps.csv"
```

| Set | Common gaps | Mean absolute level error before and after (dB) | Mean absolute envelope error before and after (dB) |
| --- | ---: | ---: | ---: |
| Development | 74 | 11.668 to 4.824 | 10.305 to 5.164 |
| Reserved | 24 | 11.866 to 5.958 | 12.019 to 6.705 |

On the reserved passages the 833 spoken samples were identical in
selection and moved by at most 0.613 ms at onset. The number of
inhalations rose from 15 to 23. Minimum measured clearance was
12.04 ms before and 18.75 ms after. The 230 ms MIDI break after
“know” in 13-0039 still cannot fit the shortest complete breath with
clearance. All 856 keys matched without early release. All twelve
MIDI replays reproduced the WAVs byte for byte. The simulated serial
attack delay was 1.104 ms at p99. Compiling 191.46 s of supplied text
took 19.21 s in 60 blocks with 315 ms minimum cumulative margin
including 450 ms preroll, excluding application startup.

The 29,987,703-byte bank measured 6.08 dB, 103.39 cents and 40 ms on
314 words with 1,878 of 2,224 voiced frames comparable. Two new pauses
and ten extensions exceeded 35 ms. There were 64 impulse candidates.
The median word duration error rose by 5 ms despite nearly unchanged
note onsets. Word alignment can shift with changes in gap energy.
The matched pause improvement does not establish natural speech rhythm.

### Separating vowel movement from word register

The optional context_pitch model fits vowel onset and release pitch in
cents relative to the centre. It keeps the centre predicted by the
existing phrase and lexical stress models. Training measures the
15, 50 and 85 percent positions on aligned vowels of at least 40 ms
and requires all three F0 values between 125 and 335 Hz. The compiler
uses the selected source durations and predicted stress. It needs no
alignment or reference audio at inference time.

```sh
python3 sounds/speech/context_pitch.py "$work/four-books" "$work/airprofile" \
    "$work/context-f0.json"
```

The Frankenstein inventory provided 57,458 eligible vowels. Four
reweighted ridge fits give 626 retained pairs of integer coefficients
in 9,596 bytes. A second training run reproduced the file byte for byte.
For localf0 add this object under `context_pitch` in a compact copy of
airprofile's phrase-model.json. For widef0 also set `register_gain` to
1.2. For mellowf0 change widef0's `gesture_gain` from 1.25 to 0.85.
For mellow omit the context model from mellowf0.

Use measure_steps.py to compare adjacent voiced words on shared time
points. The pairwise word medians in words.csv depend on which frames
are voiced in each render. Recompute pitch from the aligned waveforms
and retain only points voiced in the reference and every render. Check
that reference PCM and word intervals agree. The direction statistic
covers reference changes of at least 100 cents.

```sh
python3 sounds/speech/measure_steps.py "$work/v1-development-air12" \
    "$work/v1-development-localf0" "$work/v1-development-widef0" \
    "$work/v1-development-mellow" "$work/v1-development-mellowf0"
```

Add `--vowels` to report the intersection of eligible vowel contours
from measure_vowels.py as well. Across 32 development passages there
were 833 shared word pairs and 413 shared vowels. Median absolute
movement in the reference measured 148.40 cents between words and
82.92 cents within vowels. All table values are in cents.

| Run | Word movement | Median word step error | Vowel movement | Median vowel slope error |
| --- | ---: | ---: | ---: | ---: |
| air12 | 116.23 | 123.71 | 97.28 | 76.80 |
| localf0 | 113.19 | 123.41 | 105.46 | 76.95 |
| widef0 | 119.44 | 124.10 | 103.09 | 78.30 |
| mellow | 118.87 | 115.54 | 88.80 | 77.63 |
| mellowf0 | 119.14 | 121.90 | 92.73 | 74.72 |

Each variant selected 2,782 correct MIDI addresses with no early releases.
Mellowf0 had the lowest vowel slope error but predicted the correct
direction on 86.77 percent of the 257 distinct vowel slopes compared
with 88.72 percent for air12. The context variants used 29,997,316 bytes.
Select mellow for the reserved comparison based on its word step error
and closer vowel motion. Its phrase model uses the original vowel shapes.

On the twelve reserved passages, 289 word steps had shared voicing.
Median absolute movement rose from 94.24 to 104.96 cents against 107.56
in the original. Median error rose from 99.02 to 105.81 cents. Across
138 shared vowels median motion fell from 109.13 to 95.03 cents
against 94.78 in the original. The paired slope error rose from
70.58 to 73.36 cents. Matching the amount of movement did not predict
the right movement for each word. Keep airprofile as the baseline.

Mellow measured 6.18 dB, 106.24 cents and 40 ms on 314 words with
1,890 of 2,224 voiced frames covered. There were two new gaps and ten
extensions over 35 ms. The impulse screen flagged 71 candidates.
The 29,987,703-byte bank selected all 856 expected addresses without
early releases. All twelve MIDI replays were byte-identical. The
simulated serial attack delay was 0.937 ms at p99. Streaming took
11.23 s for 191.81 s of supplied text in 60 blocks, with 372 ms minimum
cumulative margin including a 450 ms preroll and excluding startup.

### Pitch slope at voiced sample boundaries

The compiler can penalize sudden changes in pitch slope in the provisional
MIDI mix. Set `turn_smoothing` in airprofile's phrase-model.json to select
this solver in place of `voice_smoothing`. The new solver models a
controller interval by averaging adjacent values and applying a Gaussian
with a width of 1.25 knots. Its objective includes squared distance to the
requested controller values and squared second differences of predicted
pitch. Exclude missing pitch and steps of 180 cents or more. Each of 24
accelerated gradient steps projects onto the sample selection limits.
With positive `wheel_damping`, add squared pitch steps with weight 18
and squared wheel steps with the configured damping weight.

Turn weights of 60 and 240 alone increased pitch curvature. Across
376 jointly voiced vowel centres the median mean absolute second
difference grew from 5.43 to 7.13 and 10.33 cents. The original was
2.58 cents. Use a turn weight of 10 with wheel damping of 1 and 4
for damp1 and damp4 respectively.

```sh
python3 sounds/speech/measure_sustain.py --all-voiced \
    --entry "$work/v1-development-air12" "$work/airprofile" air12 \
    --entry "$work/v1-development-damp1" "$work/damp1" damp1 \
    --entry "$work/v1-development-damp4" "$work/damp4" damp4
```

Pair 1,524 transitions by source regions and occurrence. For 1,241
transitions with five valid pitch estimates, the mean largest 5 ms
step near Note On fell from 35.07 to 29.61 and 29.09 cents. One
detected jump was close to an octave. Excluding all transitions with
a jump of 300 cents or more in any render left 1,240 transitions.
Median steps were 27.78, 24.00 and 23.55 cents. Damp1 reduced 935
of those steps. Each run reached 2,782 expected addresses without
early releases.

Across 391 matched vowel centres, p90 largest steps fell from 46.08
to 37.77 and 35.86 cents against 34.01 in the original. Median absolute
pitch movement over 40 ms fell from 43.30 to 39.87 and 37.43 cents
against 47.03 in the original. Choose damp1 for reserved evaluation
to retain more pitch movement. In 06-0031, the short break after
“possible” remains missing.

The 12 reserved passages yielded 456 paired transitions. Across the
380 with complete acoustic estimates, mean largest pitch step fell
from 35.78 to 28.54 cents and mean absolute second difference from
20.15 to 15.80 cents. The 378 pairs below 300 cents had median steps
of 26.42 and 22.74 cents. Across 138 matched vowel centres the p90
largest step fell from 40.76 to 31.96 cents against 28.69 in the
original. Median 40 ms movement fell from 46.50 to 41.98 cents against
47.57 recorded. Passage-centred word pitch spread fell from 148.68
to 140.86 cents against 188.46 recorded. Retain damp1 for transition
experiments and airprofile as the reference for phrase dynamics.

On 314 aligned words the medians were 6.13 dB, 104.96 cents and 30 ms.
The 90th percentile word timing error stayed at 120 ms. Voicing covered
1,889 of 2,224 frames. Two new gaps and eleven extensions exceeded
35 ms. There were 62 impulse candidates. All 856 attacks selected
the expected samples without early releases. Replaying the twelve
MIDI files reproduced all Python WAVs byte for byte. The playback
footprint was 29,987,741 bytes. Simulated serial attack wait reached
0.948 ms at p99. Generating 191.26 s of speech from supplied text took
13.47 s across 60 blocks with 293 ms minimum cumulative margin after
450 ms preroll, excluding startup.

### Joint text correction for timing and pitch

Use the four-book inventory and airprofile to collect training examples.
The collector rejects reserved chapters before reading alignments. It
keeps passages whose words already have pronunciations. The input has
five words of context clipped to the current clause, including the
predicted duration and register, stress position, lexical classes and
punctuation. The two targets are log duration ratio and pitch residual
in cents at voiced vowel centres. Missing pitch is masked in the loss.
The trained network runs only during text compilation.

```sh
export OPENBLAS_NUM_THREADS=1
python3 sounds/speech/phrase_net.py collect "$work/four-books" \
    "$work/airprofile" "$work/phrase-net.npz" --jobs 3
python3 sounds/speech/phrase_net.py fit "$work/phrase-net.npz" "$work/joint-net.json"
```

The matrix contains 108,099 words from 108 chapters, with 85,082
pitch targets. The training split for epoch selection excludes tracks
divisible by five. The underlying lexicon and phrase models already
use inventory data, so this split measures only the added network.
On its 22,632 validation words mean absolute log timing error fell
from 0.1686 to 0.1614 and mean absolute pitch error from 156.17 to
153.12 cents. Refit for 17 epochs on the full inventory matrix.
The tanh network has 108 inputs, hidden widths 40 and 16, and two
outputs. Store signed eight-bit weights with separate scales per
tensor. The complete JSON model takes 7,399 bytes and repeated fitting
reproduced it byte for byte.

For jointair copy airprofile and for jointdamp copy damp1. Insert the
decoded joint-net.json object under `phrase_net` in phrase-model.json
using compact JSON separators. Do not include the training matrix.
For the 32 development passages jointdamp reduced median absolute
word onset error from 225 to 210 ms compared with damp1. Word melody
correlation rose from 0.669 to 0.682. Median word distance rose from
6.27 to 6.30 dB. New gaps longer than 35 ms rose from four to six.
All 2,796 addresses matched without early releases for both variants.

On the twelve reserved passages, median absolute pitch step error on
289 shared word pairs was 99.85 cents for airprofile, 106.16 for damp1
and 98.10 for jointdamp. Across 317 shared voiced attacks, the means
of the largest 5 ms pitch steps were 32.00, 26.92 and 28.06 cents.
Jointdamp measured 6.09 dB, 106.24 cents and 40 ms on 314 words.
Voicing covered 1,877 of 2,224 frames. Two new gaps and nine extensions
exceeded 35 ms. The impulse detector flagged 66 candidates. The playback
footprint was 29,995,154 bytes. All 858 addresses matched with no early
releases and all twelve MIDI replays reproduced the WAVs byte for byte.
Simulated p99 serial attack wait was 0.947 ms. Keep the damp1 comparison
because its median word duration error was 30 ms.

```sh
python3 sounds/speech/check_stream.py "$work/jointdamp" "$work/joint-stream"
```

The check starts a fresh process and waits for each complete MIDI block
before sending the next sentence. It saves both playback paths and a
timing report. In one run startup took 2.37 s. The three blocks arrived
after 106, 299 and 167 ms each. Replaying the 1,807 channel messages
through the SMF produced the same audio for all 58 attacks. These new
sentences have no matching audiobook reference. A separate throughput
test compiled 192.89 s of supplied text in 13.48 s over 60 blocks with
335 ms minimum cumulative margin including 450 ms preroll. This excludes
startup and audio device latency.

### Calibrating phone colour after MIDI replay

Select two known-vocabulary passages lasting 6 to 14 seconds from each
Frankenstein inventory chapter. Render from text through the ordinary
MIDI file reader. Align only the resulting synthetic audio. Keep the
source grids and audio local.

```sh
cal="$work/calibration-joint"
python3 sounds/speech/calibrate_voice.py "$work/four-books" "$work/jointdamp" "$cal"
mfa align "$cal/synth" english_uk_mfa english_mfa "$cal/synth-grids" \
    --num_jobs 2 --single_speaker --clean --temporary_directory "$cal/mfa-temp"
cp "$cal/synth-grids/cori/"*.TextGrid "$cal/grids/"
python3 sounds/speech/playback_colour.py "$cal" "$work/jointdamp" "$work/groupcolour"
python3 sounds/speech/playback_colour.py "$cal" "$work/jointdamp" "$work/phonecolour" --individual
python3 sounds/speech/playback_colour.py "$cal" "$work/jointdamp" "$work/friccolour" \
    --individual --fricatives
python3 sounds/speech/measure_colour.py \
    --entry "$work/v1-development-jointdamp" jointdamp \
    --replay "$work/groupcolour" --replay "$work/phonecolour" --replay "$work/friccolour"
```

Match phone centres by sequence. Use phones lasting at least 35 ms
and within 32 dB of the clip's 80th percentile centre level. Measure
the total relative level and the shape of fourteen frequency bands.
Use the first ten bands from 90 Hz to 7.5 kHz for the mean absolute
shape error. The remaining four bands are diagnostic. The 52 training
clips yielded 4,027 matched centres. For individual correction shrink
each median towards its family median with 35 equivalent observations.
Apply gains in the stored PCM at its own rate, interpolating between
phone anchors and retaining the cut edges. Preserve all looped and
inhalation samples. No output processing is needed.

| Fixed development MIDI and grids | Vowels (dB) | Sonorants (dB) | Fricatives (dB) | Other consonants (dB) |
| --- | ---: | ---: | ---: | ---: |
| jointdamp | 4.226 | 4.669 | 5.063 | 6.433 |
| groupcolour | 4.191 | 4.673 | 4.795 | 6.412 |
| phonecolour | 4.182 | 4.658 | 4.761 | 6.392 |
| friccolour | 4.226 | 4.668 | 4.760 | 6.436 |

After full recompilation, the 936-word median distance rose from 6.30
to 6.33 dB for both broad corrections. Friccolour changed 991 samples
and retained 6.30 dB. All 2,796 attacks matched without early releases.
Use friccolour for the reserved run. Compare newly aligned results with
two `--entry` arguments to measure_colour.py, each using variant python.

For 153 shared fricatives in the twelve reserved passages mean absolute
band error fell from 4.893 to 4.742 dB. Across 334 vowels it changed
from 4.184 to 4.188 dB. The 314 word medians remained 6.09 dB,
106.24 cents and 40 ms, with 1,872 of 2,224 voiced frames covered.
Two new pauses and nine extensions exceeded 35 ms. The impulse screen
flagged 64 candidates. All 858 attacks matched without early releases.
All twelve MIDI files regenerated the Python WAVs byte for byte.
The 29,995,154-byte footprint was unchanged. Serial attack wait at p99
was 0.947 ms. The three streaming check sentences took 96, 266 and
155 ms after 2.08 s startup. All 1,818 messages reproduced identical
audio from the saved file. The change in speech colour is subtle.

### Scheduling additional control curves

Run measure_wire.py with the friccolour bank and the twelve reserved MIDI
files. Add `--lanes 6 --hz 50` for six simultaneous three-byte slots every
20 ms. Repeat with `--stagger` to space the slots evenly. At identical ticks
performance events go first. The extra slots only occupy transmission time.
The player gets the original messages with their resulting delays. This
isolates serial timing from any acoustic effects of the proposed controls.
Assume a preloaded patch, no running status and no other traffic.

| Extra curves at 50 Hz | Peak passage utilization | Attack wait p99 (ms) | Early releases |
| --- | ---: | ---: | ---: |
| None | 30.21% | 0.947 | 0 |
| 3 together | 44.61% | 3.704 | 1 |
| 3 staggered | 44.61% | 1.784 | 0 |
| 6 together | 59.02% | 6.584 | 15 |
| 6 staggered | 59.01% | 1.860 | 0 |
| 10 together | 78.22% | 10.424 | 68 |
| 10 staggered | 78.21% | 1.860 | 0 |

Use staggered slots for independent control curves. Check actual pitch,
sample selection and release timing again for each proposed patch.
This simulation does not measure firmware processing or audio quality.

### Short consonant bursts

On the 32 friccolour development passages, measure_returns.py located
nine of 241 nonperiodic flags within 0.5 ms of a note boundary, gate
or loop return. The two large peaks in 06-0022 at 11.62138 s and
06-0028 at 3.81061 s both trace back to frame 3511 of the same stored
unit, 0805, in the pitch-integrated playback clock. This unit contains
the vowel and affricate in "education". Editing the stored waveform
addresses repetitions of the same burst without adding wire traffic.

Run transient.py on the completed bank. It separates a smooth component
with a Gaussian kernel of 34 microseconds standard deviation. It compares
the residual to the louder of two 2.5 ms RMS windows, excluding the
nearest 0.55 ms on each side. Attenuation rises between seven and
seventeen times that RMS. A maximum filter and Gaussian smoothing spread
the gain over the burst. Keep the endpoints, sample rates, looped samples
and inhalations unchanged. The decision uses only the stored sample.

```sh
python3 sounds/speech/transient.py "$work/friccolour" "$work/lightburst" --depth .32
python3 sounds/speech/transient.py "$work/friccolour" "$work/softburst" --depth .65
```

Regenerate MIDI and align each render independently. Run measure_bursts.py
with one `--entry DIRECTORY VARIANT` per run. For each aligned consonant
outside the fricative and sonorant groups, locate the most energetic 1 ms
window in the 4–10 kHz band. Compare its mean power to a centred 20 ms
window. Use only the same reference consonants across all variants.
The 841 shared reference consonants had median contrast 5.664 dB and
95th percentile 10.146 dB. The recording had 175 isolated impulse
flags. Genuine releases can trigger the detector.

| Development | Changed samples | Flags | Median contrast (dB) | p95 (dB) | Mean absolute contrast error (dB) | Word distance (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| friccolour | 0 | 241 | 5.968 | 10.989 | 2.473 | 6.30 |
| lightburst | 1084 | 135 | 5.927 | 10.853 | 2.460 | 6.28 |
| softburst | 1094 | 38 | 5.875 | 10.623 | 2.426 | 6.28 |

Select softburst by the shared consonant contrast results. Its lower flag
count does not establish click-free playback. The centre spectrum error
in the other consonant group rose slightly from 6.484 to 6.501 dB in
the paired friccolour and softburst comparison. Both new variants kept
the 126.73 cent and 30 ms medians over 936 words. All 2,796 attacks
selected the expected keys with no early releases in each variant.

For the twelve reserved passages, 259 shared consonants gave a mean
absolute contrast error of 2.593 dB before and 2.571 dB after processing.
The 95th percentile fell from 10.054 to 9.636 dB against 9.472 dB in the
book. Flags fell from 64 to 13 against 50 in the recording. In 22-0056
the line still runs ahead of Cori and changes tone abruptly between words.

The 314 word results were 6.08 dB, 106.57 cents and 40 ms with 1,874 of
2,224 voiced frames comparable. Two new and nine extended gaps exceeded
35 ms. Allocation remained 29,995,154 bytes. All 858 attacks selected
the expected samples, with no early releases. All twelve MIDI files
reproduced the corresponding WAVs byte for byte. Simulated serial attack
wait was 0.9373 ms at p99. The 60 streaming blocks required 11.06 s
to compile for 192.91 s of speech. The separate three sentence test
took 94, 259 and 148 ms after 2.06 s startup. Replaying its 1,817 MIDI
messages reproduced the streamed audio exactly.

### Selecting recordings by whole-word duration

Copy softburst and set `span_weight` in phrase-model.json to 1.5
for spanlow or 4 for spanhigh. Use compact JSON separators. Each
candidate path carries the source time already assigned to its current
word. At a word boundary, split the interval between adjacent stored
phone centres in proportion to the two predicted phone durations.
For a fallback bridge, use the separate half lengths. Exclude the
initial and final silence. Compare each completed word once against
the text prediction before interior timing allowances. Allow 15 ms,
charge one weight per further 65 ms and cap at two weights. This
is an approximation. The search keeps one path per ending sample.
The subsequent MIDI sustain and pitch stages can change elapsed time.

| Development | Mean absolute word error (ms) | Total word drift (s) | Median distance (dB) | Median pitch error (cents) | New / extended gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| softburst | 45.25 | -4.97 | 6.28 | 126.73 | 6 / 31 |
| spanlow | 45.16 | -4.81 | 6.26 | 126.73 | 5 / 30 |
| spanhigh | 44.68 | -4.30 | 6.26 | 126.42 | 5 / 30 |

All three runs had 936 aligned words, median absolute onset error
210 ms and 17 missing long gaps. All 2,792 spanlow and 2,798 spanhigh
attacks selected their expected keys with no early releases. The mean
absolute clip duration error fell from 478 to 465 ms with spanhigh.
The 213 words of six to eight letters still had a median signed error
of -20 ms. This grouping is diagnostic only.

```sh
python3 sounds/speech/measure_holds.py --selection \
    --entry "$work/v1-development-softburst" "$work/softburst" \
    --entry "$work/v1-development-spanhigh" "$work/spanhigh"
```

Compare the audio in words touching the interval between the two
baseline attacks bordering each edit in the sample sequence. The
58 shared words had mean absolute duration error 46.72 versus 40.00 ms
and mean spectral distance 6.634 versus 6.490 dB. Select spanhigh
for the reserved run.

On the twelve reserved passages, mean absolute error on the 21 words
near sequence edits increased from 50.00 to 50.48 ms. Their mean
distance fell from 7.357 to 7.114 dB. The development timing gain
did not generalize. Across 314 words, medians reached 6.07 dB,
104.96 cents and 40 ms. Pitch coverage was 1,876 of 2,224 frames.
Two new and nine extended pauses exceeded 35 ms. The impulse screen
flagged 15 candidates. The opening of 13-0019 still has a noticeably
different rhythm and vowel quality from the recording.

The bank uses 29,995,170 bytes. All 858 attacks matched without early
release and all twelve MIDI replays reproduced the Python audio byte
for byte. Serial attack wait was 0.9471 ms at p99. The 60 streaming
blocks took 12.99 s to compile for 193.28 s of audio. The three modern
sentences compiled in 115, 315 and 167 ms after 2.26 s startup. All
1,817 messages reproduced identical audio from the saved file.

### Wheel timing between voiced segments

The word timing report now samples the final text target after the joint
network and before source allowances. Keep the earlier observation point
for training. On the 936 development words, the final plan had a median
absolute duration error of 24.43 ms and a mean absolute error of 37.40 ms.
SpanHigh playback differed from this plan by a median 21.24 ms.

Set `word_clock` to 0.5 or 1 in separate copies of spanhigh to reproduce
clock50 and clock100. This option requires pitch feedback. Place word
boundaries between recorded phone centres after inserting vowel notes.
Use the provisional MIDI replay to identify unvoiced frames. Protect
8 ms around voiced frames, then ramp to full control over 12 ms.
Integrate pitch increments and compare elapsed word time with the
prediction. Ignore errors up to 12 ms and words with less than 12 ms
of usable control time. Approximate the pitch change with the derivative
of the exponential rate at unity. Smooth the change, mask voiced spans
and apply the original attack guards. No additional bank PCM is needed.

| Development | Mean absolute word error (ms) | p90 (ms) | Median distance (dB) | New / extended pauses |
| --- | ---: | ---: | ---: | ---: |
| spanhigh | 44.68 | 110 | 6.26 | 5 / 30 |
| clock50 | 43.15 | 100 | 6.30 | 5 / 29 |
| clock100 | 42.19 | 100 | 6.31 | 6 / 30 |

Both trials retained all 2,798 expected attacks without early releases
and the 30 ms and 126.42 cent medians. Clock100 reduced the median
render-to-plan error to 17.86 ms. The impulse screen flagged 45
candidates. The missing pause after “before our eyes” in 06-0080
remains apparent. Select clock100 to check whether reducing the timing
error transfers to the reserved chapters.

On the 314 reserved words, the plan itself was short by 19.01 ms on
average. Its median absolute error was 25.48 ms. Clock100 reduced median
absolute render-to-plan error from 23.44 to 19.57 ms. Against the book,
the mean absolute duration error fell from 52.04 to 49.65 ms. The
median fell from 40 to 30 ms as 158 rather than 152 words fell within
30 ms. Only 129 fell within 20 ms in both runs. Signed bias worsened
from -17.07 to -19.33 ms. Median word distance rose from 6.07 to
6.18 dB and median pitch error fell to 103.70 cents. The pitch measure
covered 1,880 of 2,224 frames. Two new pauses and ten extensions exceeded
35 ms. The impulse screen flagged twelve candidates. The breath after
"brother" in 13-0019 still leaves too little time before the next phrase.

Clock100 requires 29,995,185 bytes. All 858 addresses matched without
early releases and all twelve saved files reproduced the Python WAVs
byte for byte. The simulated serial attack delay at p99 was 0.9406 ms.
The 60 streaming blocks took 11.37 s for 192.75 s of speech. The three
modern sentences took 113, 298 and 160 ms after 2.19 s startup, with
identical audio from the 1,766 saved messages. Keep spanhigh as the
spectral baseline and clock100 as the timing comparison.

### Protecting consonant colour during wheel timing

The full wheel correction increased upper-band error at sibilant centres.
Compare the following four runs with measure_colour.py using
`--consonants` and one `--entry RUN VARIANT` per run. The upper value
is the mean absolute relative level error in the 3–4, 4–5.5 and
5.5–7.5 kHz bands. Use only phone centres shared by all four alignments.
The sibilant group includes /s z ʃ ʒ/. The stop group includes /p t k b d ɡ/
and excludes affricates.

Set `protect_noise` to `"hold"` or `"centre"` in separate copies of
clock100. The compiler reuses the 2,048-point autocorrelation FFT of
each provisional 24 ms playback frame. Integrate 3–10 kHz power with
one-sided Parseval scaling. Reduce the timing adjustment linearly in dB
from full at about -48 dBFS to zero at -32 dBFS with 6 ms Gaussian
smoothing. Hold retains the pre-existing bend under full protection.
Centre also moves the underlying wheel towards neutral subject to the
voiced-frame mask. Both retain catalogue guards.

| Development | 307 sibilants upper (dB) | 424 stops upper (dB) | Mean absolute duration error (ms) | Word distance (dB) |
| --- | ---: | ---: | ---: | ---: |
| spanhigh | 3.002 | 7.409 | 44.68 | 6.26 |
| clock100 | 3.580 | 7.575 | 42.19 | 6.31 |
| noisehold | 3.001 | 7.409 | 43.40 | 6.31 |
| noisecentre | 2.954 | 7.397 | 43.39 | 6.30 |

All 2,798 attacks matched without early releases for both new runs.
Both kept 30 ms median and 100 ms p90 absolute word duration errors
and 126.42 cents median pitch error. Select noisecentre for the
reserved run based on consonant colour. The changes in 06-0080 are
subtle. The pause after "eyes" is still missing.

In the twelve reserved passages, the upper-band error on 98 shared
sibilants fell from 3.589 to 3.045 dB compared with clock100. For
131 stops it rose from 6.398 to 6.524 dB. The 314 word medians reached
6.09 dB, 104.96 cents and 30 ms with 1,882 of 2,224 voiced frames
covered. Two new and ten extended pauses exceeded 35 ms. The impulse
screen flagged 13 candidates. All 858 attacks selected their expected
keys without early releases, with 0.892 ms simulated p99 attack wait.
All twelve MIDI files reproduced identical WAVs. Allocation was
29,995,210 bytes. The 60 streaming blocks took 12.13 s for 192.60 s
of audio. The three modern sentences took 96, 284 and 163 ms after
2.19 s startup. All 1,756 messages reproduced the streamed audio.

### Phrase position and reduced pronunciations

Use a fresh copy of noisecentre without its phrase-model.json and run

```sh
python3 sounds/speech/phrase_forms.py "$work/four-books" "$work/noisecentre" \
    "$work/weakforms/phrase-model.json"
```

Group the Frankenstein inventory by initial and noninitial word position
after applying the same comma linking as the compiler. Require a complete
token match to the word grid. Count phones by their centres. A variant
requires at least 40 observations in both positions, at least 60 percent
support in the selected position and at most 25 percent in the other.
Preserve existing context-specific entries. The only selected change
was /ənd/ for noninitial "and", found in 574 of 857 noninitial and 84
of 1,655 initial positions. Only text determines the variant at runtime.

On 18 applicable development words the mean absolute duration error
fell from 45.00 to 34.44 ms and mean distance from 8.094 to 7.808 dB.
Across 30 words near sample edits, measure_holds.py with --selection
gave 62.33 to 52.00 ms and 7.778 to 7.518 dB. Over all 936 words the
median distance increased from 6.30 to 6.31 dB. New and extended gaps
fell from six and thirty to five and twenty-nine. All 2,805 attacks
matched without early releases. The shorter vowel in 06-0002 still
runs directly after "integrity" where the book contains a pause.

The four applicable reserved words gave the opposite result, increasing
from 67.50 to 97.50 ms and 6.623 to 7.343 dB. Only two MIDI files
changed. In 13-0052 the vowel in "wonderful and sublime" sounds less
prominent, but both long "and" tokens in 13-0030 became even shorter.
Across eight words near the edits, duration error rose from 93.75 to
120.00 ms. Overall medians were 6.09 dB, 103.70 cents and 30 ms, with
1,884 of 2,224 voiced frames covered. The 29,995,350-byte trial retained
all 858 attacks and twelve exact replays. Phrase position alone is
insufficient for reduction. Keep the optional model off in noisecentre.

### Phrase openings and endings

Use measure_cadence.py with one `--entry RUN VARIANT BANK` per render.
For each phrase of at least four words compare the mean pitch in cents
of the first pair with the last pair. Require three voiced observations
per anchor word in each take. Measure the reference independently of
the replay voicing mask and retain only phrases shared by all runs.
A positive value means a falling contour.

Start from noisecentre. In sourcepitch set `selection_pitch` to 1 in
phrase-model.json. Centre the recorded pitch search on the network's
predicted word register and retain the intervals between phone targets.
On the 47 development words near sequence changes, mean distance fell
from 7.110 to 6.969 dB but mean absolute duration error rose from 47.23
to 59.57 ms. Across 82 shared phrases the median pitch fall changed
from 310.02 to 308.88 cents against 407.09 cents recorded.

For edgecadence copy noisecentre except for phrase-model.json and run

```sh
python3 sounds/speech/cadence.py "$work/calibration-joint" "$work/noisecentre" \
    "$work/edgecadence/phrase-model.json"
```

Fit a robust residual in cents from the 52 jointdamp inventory replays.
Use 1,274 matched words with at least three comparable voiced frames.
The inputs are opening and ending proximity, terminal punctuation
and phrase length. Limit the predicted correction to 120 cents.
Over 81 shared development phrases the mean absolute pitch fall error
decreased from 162.65 to 158.90 cents. However, the total word duration
shortfall increased from 5.01 to 6.29 seconds.

For tilt25 and tilt50 set only `phrase_contrast` to 0.25 and 0.5
respectively in copies of noisecentre. Preserve the first and last pairs
as groups and use a cosine transition between them. Scale their predicted
pitch difference by the setting and cap the added difference at 150 cents.
Subtract the duration-weighted mean of this correction. Use the joint
network duration predictions before source timing allowances. Phrases
shorter than four words keep their original pitch targets.

```sh
python3 sounds/speech/measure_cadence.py \
    --entry "$work/v1-development-noisecentre" noisecentre "$work/noisecentre" \
    --entry "$work/v1-development-tilt25" tilt25 "$work/tilt25" \
    --entry "$work/v1-development-tilt50" tilt50 "$work/tilt50"
```

The 79 shared development phrases had a median fall of 408.22 cents
in the book. Use measure_continuity.py on the same three runs to
check the largest 5 ms pitch step within each of 393 shared vowels.

| Development | Median fall (cents) | Mean absolute fall error (cents) | p90 step (cents) | Word distance (dB) |
| --- | ---: | ---: | ---: | ---: |
| noisecentre | 310.05 | 163.64 | 40.54 | 6.30 |
| tilt25 | 374.05 | 138.85 | 43.22 | 6.33 |
| tilt50 | 412.79 | 135.59 | 44.30 | 6.39 |

Both settings preserved all 2,798 attacks without early releases, with
126.42 cents median voiced error and 30 ms median word duration error.
Select tilt25 for the reserved comparison. It retains most of the fall
error reduction with smaller changes to vowel steps and spectra. The
break after "pleasure" in 06-0055 remains missing at both settings.

Across 20 shared reserved phrases the reference fall was 355.45 cents.
Tilt25 moved the median from 320.94 to 365.93 cents and reduced mean
absolute error from 116.17 to 104.11 cents. The p90 step on 132 shared
vowels fell from 35.27 to 34.34 cents. The 314 word medians were
6.19 dB, 101.87 cents and 30 ms. The mean absolute word duration error
rose from 50.06 to 51.62 ms. Pitch coverage was 1,883 of 2,224 frames.
Two new gaps and ten extensions exceeded 35 ms. Twelve impulse flags
remain. The opening of 22-0056 still sounds hurried and uneven.
Retain noisecentre for spectral comparisons and tilt25 for phrase pitch.

All 858 attacks selected their intended samples without early releases.
The twelve MIDI replays were byte identical to the Python audio.
Allocation was 29,995,233 bytes. Serial attack wait was 0.9373 ms at
p99. The 60 streaming blocks took 11.09 s to compile for 192.58 s of
audio. Three modern sentences took 93, 256 and 144 ms after 2.05 s
startup and all 1,751 messages reproduced the streamed audio.

### Preparing samples for final wheel curves

Use performed_bends.py to compile only known-vocabulary inventory
passages through the final pitch feedback, onset guards and unvoiced
timing controller. The default selects up to twenty texts of six to
fourteen seconds per Frankenstein inventory track. Each attack starts
its own source clock at the current phase of the shared MIDI wheel.
Integrate the exact increment between controller events. Look up the
active bend at each source grid position, including notes which start
partway through a bend. Use full-rate equivalent frames for both
storage rates. Exclude looped vowels and inhalations.

```sh
python3 sounds/speech/performed_bends.py "$work/four-books" "$work/tilt25" \
    "$work/tilt25-performed.npz" --jobs 5
for mode in mean vowel down
do
    bank="$work/finalbend$mode"
    python3 sounds/speech/formant_bank.py "$work/tilt25" \
        "$work/tilt25-performed.npz" "$bank" --mode "$mode"
    python3 sounds/speech/measure_bend_spectrum.py "$bank" \
        "$work/v1-development-tilt25" tilt25
done
```

Mean shrinks the average curve towards zero with three neutral
observations. Vowel smooths individual curves over two grid steps,
takes the median and weights it by directional agreement and the
sample count divided by the count plus two. Interpolate the resulting
strength between vowel and nonvowel centres. Down additionally
ignores all positive shifts. Each mode uses the phase-preserving
envelope adjustment in bend_envelope.py. Only stored PCM changes.
The training archive stays local and is unnecessary at playback.

The local archive contains 32,054 attacks on 2,554 one-shots from
482 inventory texts. The median sample occurs eight times. For 1,297
samples the mean bend over one attack exceeded 80 cents and the mean
over another fell below -80 cents. A single static envelope therefore
has to accommodate both directions.

For the 32 development passages, hold the tilt25 MIDI and alignments
fixed. The numbers below are median performed spectral distances at
vowel centres in dB. The neutral-speed diagnostic for the original
tilt25 bank gave 5.328 dB across all 642 vowels. It changes vowel
pitch and duration and serves only to isolate the playback effect.

| Preparation | Changed samples | All 642 | Down 158 | Centre 172 | Up 138 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tilt25 | 0 | 5.777 | 6.090 | 5.040 | 6.415 |
| mean | 2548 | 5.641 | 5.857 | 5.060 | 6.213 |
| vowel | 2084 | 5.646 | 5.842 | 5.022 | 6.339 |
| down | 1455 | 5.686 | 5.789 | 5.045 | 6.415 |

Recompile the strongest overall and downward corrections from text.
Across all 936 development words the median distance fell from 6.33
to 6.29 and 6.31 dB respectively. The pitch error fell from 126.42
to 125.20 and 124.60 cents. The 30 ms median word duration error
and 210 ms median onset error did not change. All 2,798 attacks
matched in each run with no early releases. The impulse screen flagged
57 and 53 candidates versus 48 for tilt25. On 81 shared phrases the
mean absolute pitch fall error changed from 137.53 to 136.98 and
139.22 cents. Select mean for the reserved run. The difference in
06-0055 is subtle and the missing pause remains audible.

With fixed tilt25 MIDI, the 201 reserved vowel centres improved only
from 5.801 to 5.779 dB. Smoothed envelope distance rose from 3.581 to
3.674 dB. After recompilation from text the 314 word medians reached
6.15 dB, 101.87 cents and 30 ms. Pitch coverage fell from 1,883 to
1,865 of 2,224 frames. Two new gaps and eight extensions exceeded
35 ms. The impulse detector flagged eleven candidates. The mean pitch
fall error on 20 shared phrases fell from 104.11 to 100.18 cents.
The p90 largest step on 138 shared vowels fell from 39.73 to 38.85 cents.
In 13-0039 the pause after "I know" and the shortened "I feel" remain
distinct from the book. The recording still has smoother links.

All 858 attacks matched with no early release and all twelve MIDI
files reproduced the Python WAVs byte for byte. The footprint stayed
at 29,995,233 bytes. Simulated serial attack wait at p99 was 0.9244 ms.
The 60 streaming blocks took 11.37 s for 192.56 s of audio. The modern
sentences took 102, 270 and 150 ms after 2.06 s startup. The saved
1,753 messages reproduced the streamed audio.

### Reading pauses and paragraph boundaries

Run the following on the local inventory. Use the output as
phrase-model.json in a copy of finalbendmean called readgap. Preserve
blank lines from the source text when compiling. Flattened alignment
transcripts lose the paragraph signal.

```sh
python3 sounds/speech/reading_pause.py "$work/four-books" "$work/finalbendmean" \
    "$work/reading-fit.json"
python3 sounds/speech/measure_wire.py "$work/readgap" \
    "$work/v1-evaluation/readgap/"*.mid --lanes 3 --hz 50 --stagger
```

Fit punctuation-specific robust regressions on aligned inventory
chapters. Predict from the preceding phrase and, for commas, one word
of lookahead. A blank line after a period adds the median residual
of 481 ms. In the stream test with "She left." followed by "She came."
a second newline moved every subsequent message by 21,212 frames at
44.1 kHz. All MIDI payloads remained identical.

In five folds grouped by chapter, compare against training medians
grouped by mark and, for commas, word count. Mean absolute gap error
fell from 505 to 310 ms on 181 paragraph periods and from 246 to
235 ms on 726 other periods. On 88 ordinary question marks the error
rose from 310 to 314 ms. Across 83 internal marks in the 32 development
renders the mean absolute error fell from 137 to 130 ms. The variant
with period changes alone reached 133 ms. Choose readgap on development.

The twelve reserved passages had 29 internal marks. Mean absolute gap
error fell from 162 to 149 ms, with the same 110 ms median. Both
periods together improved on average, while commas worsened from 116
to 121 ms. Five long gaps were missed. Two new gaps and eight extensions
exceeded 35 ms. The impulse screen flagged 16 candidates, up from 11.
These flags need listening checks. In 13-0039 the delivery from
"I feel" through "innocent" is still compressed and uneven.

The 314 words reached medians of 6.13 dB, 102.47 cents and 30 ms.
Comparable pitch covered 1,856 of 2,224 frames. The playback budget
estimate is 29,995,739 bytes. All twelve MIDI replays matched the
Python WAVs byte for byte. All 859 attacks addressed the intended
samples. Streaming compiled 60 blocks in 10.95 s for 199.98 s of
output. The three modern sentences reproduced the streamed audio
from 1,753 saved messages.

The reserved MIDI files contain 22,569 wheel and 6,035 CC2 messages.
The parallel filter path is inactive. At 791 of 859 note starts one
other note was still held. A shared filter change can affect both
sides of a join. The serial MIDI simulation reached 29.82% maximum
passage utilization and 0.924 ms p99 attack queueing delay. Three
hypothetical staggered 50 Hz CC streams raised these to 44.22% and
1.753 ms with no premature releases. This only tests transport load.

### Consonant timing within a word

Copy readgap and set `interior_consonants` to 1 in phrase-model.json
for weakshare. In a second copy called stopspace also set
`stop_closure_ms` to 12. Use compact JSON separators. Keep the original
paragraph boundaries when compiling the 32 development passages.

```sh
python3 sounds/speech/measure_phone_duration.py \
    "$work/v1-development-readgap" "$work/v1-development-weakshare" \
    "$work/v1-development-stopspace"
```

The source selection budget for longer interior words used to scale
every phone equally. Distribute this allowance first among consonants
and schwa, up to 20 ms per eligible phone. Spread any remainder
proportionally as before. In stopspace, look for disconnected joins
inside oral stops with at least 2 ms of low energy on each side.
Measure consecutive 2 ms intervals below 700 RMS in signed 16-bit PCM.
Delay the next MIDI attack and all following events by up to 12 ms
towards 30 ms of closure. Skip continuous takes. Apply timing before
the shared pitch wheel and breath envelopes are compiled.

The aligned pronunciation matched across all four recordings for
855 of 936 words. The mean signed duration errors in milliseconds
on the shared subset were as follows.

| Variant | 1,964 consonants | 344 schwas | 996 other vowels |
| --- | ---: | ---: | ---: |
| readgap | -5.29 | -8.58 | +7.83 |
| weakshare | -5.29 | -7.65 | +6.57 |
| stopspace | -5.04 | -7.59 | +6.83 |

Both variants reached 6.26 dB on the full development set, down from
6.33 dB. The word duration median stayed at 30 ms. Both had four
new gaps and 30 extensions over 35 ms. All 2,779 attacks matched in
both cases. Choose stopspace for the reserved test because the median
absolute onset error was 200 ms versus 210 ms for weakshare and the
p90 word duration error was 100 ms versus 105 ms. Pitch error rose
from 124.6 to 125.2 cents. Listening to 06-0083 still reveals rushed
delivery across the missing breath between "points" and "served".

On the twelve reserved passages, 297 of 314 words shared aligned
pronunciations with readgap and the book. Mean absolute duration error
fell from 31.79 to 30.55 ms for non-schwa vowels and from 10.27 to
9.27 ms for schwa. It rose from 22.03 to 22.09 ms for consonants.
The signed bias on /t/ was still -17.22 ms. The median absolute onset
error fell from 260 to 245 ms. Total word time remained 6.01 seconds
short. The 314 word medians were 6.14 dB and 30 ms. Voiced pitch error
was 101.87 cents across 1,875 of 2,224 reference frames. Two new gaps
and eight extensions exceeded 35 ms. Five long pauses were missed.
There were thirteen impulse candidates versus sixteen for readgap.
Delivery still sounds compressed in 13-0039. Keep the controls optional.

All 853 note addresses matched. The simulated wire had no early
releases and p99 attack delay was 0.9373 ms. MIDI replay matched
all twelve output WAVs byte for byte. The bank used 29,995,784 bytes
including reserves. Sixty streaming blocks took 11.40 s for 199.82 s
of audio. The three modern sentences compiled in 99, 272 and 156 ms
after 2.13 s startup. Replay of 1,767 messages reproduced the stream.

### Phase advance of individual harmonics

Starting from stopspace set `phase_harmonics` to 18 for partials or
55 for overtone in the compact phrase-model.json. The compiler scores
each candidate MIDI trigger over six estimated periods in the bent
sample overlap. Five Hann windows each span two periods, with a hop
of one period. Compare successive unit phasors for the phase advance
of harmonics 1 through 8. Weight the squared difference by the smallest
square root of magnitude across the three windows involved. This
reduces the influence of vanishing partials. The existing level and
period scores still apply. Playback uses ordinary MIDI note timing.

```sh
python3 sounds/speech/compare_phase.py \
    --entry "$work/v1-development-stopspace" "$work/stopspace" \
    --entry "$work/v1-development-partials" "$work/partials" \
    --entry "$work/v1-development-overtone" "$work/overtone"
```

The development passages had identical sample sequences and 1,009
shared vowel joins. For 799 joins all five pitch estimates 5 ms
apart were valid in all three renders. Compare the largest absolute
step within each of these 20 ms intervals.

| Variant | Voiced joins | Median step (cents) | p90 step (cents) | p90 level step (dB) | Word spectral distance (dB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| stopspace | 812 | 24.13 | 59.32 | 1.190 | 6.26 |
| partials | 832 | 22.58 | 53.21 | 1.184 | 6.28 |
| overtone | 842 | 22.51 | 49.60 | 1.172 | 6.29 |

Pick overtone for the reserved test on join motion and pitch coverage.
All 2,779 attacks selected the expected samples in both trials. The
impulse screen flagged 55, 53 and 54 candidates respectively. The
number of new gaps over 35 ms rose from four to five with overtone.
In 06-0028 the difference at "niece" is subtle. The missing pause
after "yourself" remains easy to hear.

On the reserved passages, 233 of 284 joins were voiced in both renders.
The p90 maximum step fell from 64.51 to 49.41 cents and from 1.144 to
1.090 dB. Median pitch step fell from 24.53 to 22.41 cents, while the
median level step rose from 0.602 to 0.611 dB. Across all 314 words
the medians were 6.10 dB, 101.87 cents and 30 ms. Pitch coverage was
1,881 of 2,224 frames. The p90 absolute duration error rose from 110
to 120 ms. Two new gaps and eight extensions exceeded 35 ms. Five long
gaps were missing and thirteen impulse candidates remain. In 13-0030
the phrase following "tears" still starts noticeably early.

All 853 sample addresses matched without early releases. The p99
simulated wire delay at attacks was 1.012 ms. All twelve MIDI files
reproduced their Python WAVs byte for byte. The bank occupied
29,995,805 bytes including reserves. The 60 streaming blocks took
13.03 s for 199.83 s of audio. Startup took 2.47 s. The three modern
sentences took 129, 336 and 179 ms to compile and replay of all 1,776
messages reproduced the streamed audio.

### Predicting a breath group from elapsed speech and dependency structure

Use the local parser from the dependency parsing experiment. The
grammar and its Python module are compiler dependencies only.

```sh
grammar="$work/tooling/grammar/english.udpipe"
python3 sounds/speech/breath_group.py "$work/four-books" "$grammar" \
    "$work/breath-location.json"
```

In a copy of overtone put the fitted object under `breath_group` in
phrase-model.json using compact JSON separators. Link english.udpipe
into the compiler directory. This gives airgroups. For airrest set
`inhale` inside that object to true. Keep this option off by default.

The first logistic model estimates whether a clause has an internal
pause of at least 120 ms. The second model ranks locations given that
a break exists. Both use an approximate speaking time estimated from
spelling, lexical categories and the spans of syntactic dependencies.
Two words must remain on either side. Use thresholds of 0.7 for the
clause and 0.4 for its best location. In five folds grouped by chapter
97 of 7,114 inventory clauses passed. Of those 76 had a pause and
52 had one at the predicted position. The median gap at the selected
locations was 290 ms. Retraining on the cached inventory parses
reproduced the serialized weights exactly.

In the development set only three of 32 MIDI files changed. The
290 ms target left about 226 ms between notes. Airrest reserves the
shortest complete inhalation and two 12 ms margins at inferred breaks.
The extra note uses a sample already present in the bank.

| Passage and following word | Book (ms) | overtone (ms) | airgroups (ms) | airrest (ms) |
| --- | ---: | ---: | ---: | ---: |
| 06-0006 where | 0 | 0 | 310 | 330 |
| 06-0055 into | 510 | 0 | 290 | 310 |
| 06-0083 served | 410 | 0 | 290 | 310 |

The inhalation after "points" is audible in 06-0083. In 06-0006 the
break should have come earlier, before "in the same country".
Missed long gaps fell from 17 to 15 but new gaps over 35 ms rose
from five to six. Spectral distance rose from 6.29 to 6.32 dB.
All 2,782 attacks matched with no early releases in the serial MIDI
simulation. All three changed files replayed byte for byte without
the grammar module. The airrest bank used 29,996,799 bytes including
reserves. The external parser is absent from MIDI playback.

The twelve frozen passages triggered no inferred breaks. Recompiling
them produced identical MIDI and audio to overtone, leaving all five
missed pauses. Streaming took 11.87 s for 200.80 s across 60 blocks.
A separate cold start with the long first clause of 06-0083 took
3.24 s to initialize and 534 ms to compile, exceeding the 450 ms
lead for that first block. All 1,848 messages replayed exactly.

### Streaming latency and unchanged MIDI

Run each probe in a new process and choose an unused output directory.
The experimental airrest compiler also requires the local UDPipe module
and grammar described above. The ordinary overtone compiler runs without
them.

```sh
python3 sounds/speech/check_stream.py "$work/overtone" "$work/overtone-cold" --long-first
python3 sounds/speech/check_stream.py "$work/airrest" "$work/airrest-cold" --long-first
```

The probe sends the first 19 words of development case 06-0083 as a
complete sentence followed by three modern sentences. The consumer
starts its clock after receiving the ready header. The first block
has 450 ms of lead. Each later block is due at the preceding block's
buffer end. The margin includes message serialization and pipe transit
up to the completion record. A negative margin means a missed deadline.
Initialization time is reported separately.

Reuse the analysis resampling kernel and window for each voice. Bound
the PCM caches to 256 raw and 128 analysis samples and the oscillator
increment cache to 32,768 entries. The MIDI compiler looks up wheel
changes directly on the warped clock. The period search pads through
the last requested autocorrelation lag. The interpolator uses the high
fractional bits of Q15 phase to address the same 256 coefficient rows.

Recompilation of the 32 development and twelve reserved passages with
both banks reproduced all 88 MIDI files and decoded WAVs byte for byte.
No one-shot ended early across 7,267 note attacks. Each of the six
fresh streaming processes reproduced its output exactly over MIDI.

| Bank | Startup range (s) | First block at consumer (ms) | Smallest margin (ms) |
| --- | ---: | --- | ---: |
| overtone | 2.20–2.40 | 364, 367, 359 | 83 |
| airrest | 3.27–3.36 | 382, 392, 417 | 33 |

Across the separate 60-block stream overtone used 10.01 s for 199.83 s
of speech. Airrest used 12.65 s for 200.80 s. One later airrest block
took 603 ms. Buffered output covered this during continuous compilation.
These runs do not establish a worst-case first-block latency under load.

### Limits of connected speech with the existing recordings

Use the original text with paragraph breaks. Match the development MIDI
case names to the corpus manifest. The coverage calculation minimizes
vowel splices over the available sequences for the chosen pronunciation,
ignoring pitch, duration, note collisions and the later sustain pass.
It treats adjacent regions of the same continuous take as connected.

```sh
python3 sounds/speech/vowel_coverage.py "$work/overtone" \
    "$work/alignment/clips.json" "$work/v1-development-overtone" --g2p english_uk_mfa
python3 sounds/speech/measure_takes.py \
    --entry "$work/v1-development-overtone" "$work/overtone"
```

Across 936 development words and 1,467 vowels the minimum was 606
vowel splices. The actual planner chose 679 before sustain. Reopening
short vowels added 28. There were 292 inserted nuclei. The final score
had 1,005 vowel splices including changes to connected source pairs.
The MIDI replay showed 2,574 changes of take inside aligned words.
Only 55 words had no such change. This last count does not detect a
silence bridge between two disconnected phones.

Make separate copies of overtone with the following compact JSON
settings in phrase-model.json. Keep the playback PCM unchanged.

| Variant | Setting | Internal vowel splices | Median word distance (dB) |
| --- | --- | ---: | ---: |
| overtone | unchanged | 1,005 | 6.29 |
| pairedstop | closure_cost 2 | 989 | 6.31 |
| quietstop | closure_cost 2, other_places true | 974 | 6.29 |
| flankjoin | flank_weight 0.75 | 990 | 6.32 |
| loopexit | exit_weight 1 | 1,004 | 6.26 |

Pairedstop allows a quiet unvoiced closure at the end of a longer
take to stand in for the other stop at the same place of articulation.
The next recording supplies the intended release. Quietstop admits
other places with an additional penalty. In 68 words near edits in
either variant, mean distance rose from 6.800 to 6.902 and 7.029 dB
respectively. Flankjoin penalizes vowel edges with dissimilar spectra
in the prepared PCM. In 25 affected words mean distance rose from
7.154 to 7.186 dB. Leave all three experiments disabled.

### Spectrum at the end of a held vowel

Loopexit scores the last 25 ms analysis window centred 14 ms before the
planned join using the repeated waveform at the predicted gate length.
The gate includes local and residual timing changes. The analysis uses
the sample clock before wheel warping. Previously the score always used
the end of the original one-shot. Playback and the loop headers stay
the same. Compare the affected words and the corresponding exits.

```sh
python3 sounds/speech/measure_holds.py --selection \
    --entry "$work/v1-development-overtone" "$work/overtone" \
    --entry "$work/v1-development-loopexit" "$work/loopexit"
python3 sounds/speech/measure_sustain.py \
    --entry "$work/v1-development-overtone" "$work/overtone" overtone \
    --entry "$work/v1-development-loopexit" "$work/loopexit" loopexit
```

On 40 development words near edits the mean spectral error fell from
7.376 to 7.313 dB. Mean absolute duration error stayed at 48 ms.
Of 280 paired exits, 20 used a different nucleus. In the 16 changed
exits with complete pitch measurements, mean maximum step rose from
27.37 to 30.23 cents. The difference in "although" in 06-0033 is
subtle. Select loopexit for the reserved comparison on the lower
development spectral and pitch medians, 6.26 dB and 122.83 cents.

This improvement did not transfer to the twelve reserved passages.
On seven words near sample edits, mean spectral error rose from 7.092
to 7.864 dB and mean absolute duration error from 71.43 to 75.71 ms.
Among the 314 aligned words the medians reached 6.12 dB, 101.27 cents
and 30 ms. Comparable pitch covered 1,882 of 2,224 frames. Two gaps
were new and eight were extended by more than 35 ms. Five long pauses
were missing. The impulse screen flagged thirteen candidates.

All 850 attacks selected their intended samples. Serial MIDI simulation
reported no early releases. All twelve MIDI replays matched their Python
WAV files byte for byte. The bank used 29,995,821 bytes. The long-first
streaming test received its first block in 389 ms and the 3,542 messages
replayed exactly. Keep overtone as the baseline for further work.

### Replacing repeated vowel splices with complete recordings

Run the survey over the four-book inventory. Keep generated usage files,
sample banks and source audio local. The bank builder accepts the same
inventory and the original overtone bank.

```sh
python3 sounds/speech/vowel_usage.py "$work/four-books" "$work/overtone" \
    "$work/overtone-vowel-usage.json" --jobs 4
python3 sounds/speech/link_bank.py "$work/four-books" "$work/overtone" \
    "$work/overtone-vowel-usage.json" "$work/whole250" \
    --vowels --count 250 --normalize --link-weight 4
python3 sounds/speech/take_context.py "$work/four-books" "$work/overtone" \
    "$work/whole250" "$work/context250"
```

The survey planned 3,939 complete known-vocabulary texts. It counted
106,536 vowel splices across eligible pairs of recordings. Score each
missing sequence once per use plus one for an intervening sustained
vowel. For example the phones in "thought" had 129 requests and 129
sustains. These counts describe phone sequences and can include other
words. Search three to seven consecutive phone centres in the aligned
inventory. Require at least three candidate recordings. The preferred
duration quantile rises from 0.5 to 0.8 with the fraction of requests
using a sustained vowel. Score candidates by duration, source chapter,
voiced level, pitch and alignment coverage.

Protect the last ordinary take of each diphone and the dedicated
regions. Replace the least used remaining takes. Normalize new PCM
using the phone and transition profiles from Frankenstein inventory
chapters. The two recomputed profile dictionaries matched all 935 and
1,149 previously cached arrays. Pack selected one-shots at half rate
and reassign note addresses within each velocity layer. All variants
retain the same 1,448 ordinary diphones and 2,880 MIDI addresses.

For whole100 use a count of 100. For raw100 omit normalization at the
same count. Context250 adds one word-boundary mask per replacement.
Bit i marks a word start between phone centres i and i+1. Require this
pattern in the text when selecting a take or opening a short vowel.
Compare different recordings by track and source interval because a
replacement reuses the old file name.

| Development bank | Attacks | Internal vowel cuts | Median dB | Median cents | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| overtone | 2,779 | 1,005 | 6.29 | 125.20 | 29,995,805 |
| raw100 | 2,744 | 958 | 6.28 | 124.60 | 29,993,112 |
| whole100 | 2,744 | 958 | 6.27 | 124.60 | 29,993,112 |
| whole250 | 2,710 | 899 | 6.28 | 122.26 | 29,994,424 |
| context250 | 2,724 | 914 | 6.29 | 122.83 | 29,997,925 |

On the 251 words near edits in the three normalized variants, the
baseline mean absolute duration error was 44.50 ms. Whole100 reached
46.22 ms, whole250 46.45 ms and context250 45.46 ms. The corresponding
mean spectral errors were 6.781, 6.754, 6.776 and 6.758 dB. The
boundary mask prevented a take spanning "and unbending" in 06-0006.
This reduced the absolute error on "unbending" from 410 to 200 ms.
Select context250 for the reserved test as a compromise between retained
vowels and timing. The impulse screen flagged 60 candidates versus 54
in overtone. Every development attack matched in each variant.

In the twelve reserved passages context250 reduced internal vowel cuts
from 284 to 253. Inserted nuclei fell from 78 to 69, occupying 7.65 s
instead of 8.94 s of MIDI playback. But only 16 of 314 words had no
internal cuts, up from 14. Mean absolute duration error across 68 words
near edits rose from 59.85 to 61.76 ms and mean spectral distance from
6.324 to 6.419 dB. Full medians reached 6.13 dB, 101.87 cents and 30 ms
with pitch coverage of 1,878 of 2,224 frames. Five long pauses were
missed. Two new gaps and eight extensions exceeded 35 ms. The impulse
screen flagged 14 candidates. The line "I feel she was innocent" still
sounds hurried. Keep overtone as the reference for the next trial.

All 834 attacks selected the intended sample. No early releases occurred
in the simulated serial transmission. MIDI replay reproduced all twelve
Python renders byte for byte. The long-first stream took 353 ms after
2.09 s of initialization and reproduced the output from 3,591 messages.

### Predicting the parallel bandpass from vowel and bend

```sh
python3 sounds/speech/measure_filter_transfer.py "$work/overtone" \
    "$work/v1-development-overtone" overtone
```

At each aligned vowel centre compare dry playback with 48 fixed BP12
settings (12 cutoffs, two resonances, CC53 at 16 or 32). Apply each
setting to the entire recording to exclude controller transients. Choose
the lowest mean gain-adjusted log-mel distance on the other 31 passages
in chapter 6. Use dry for unseen groups. Bend bins split at ±100 cents.
Aligned phone identities are diagnostic only. This experiment estimates
transfer across texts without generating a new MIDI performance.

| Grouping | Median distance (dB) | Mean change from dry (dB) | Better / worse |
| --- | ---: | ---: | ---: |
| Dry | 5.631 | 0 | 0 / 0 |
| Global | 5.652 | 0.000 | 326 / 324 |
| Bend | 5.635 | -0.027 | 353 / 297 |
| Vowel | 5.640 | -0.008 | 327 / 315 |
| Vowel and bend | 5.700 | -0.017 | 330 / 296 |

None of the groupings improved the median across 650 centres. Keep
overtone dry. Its twelve reserved files use 853 note attacks, 22,525
pitch wheel messages and 6,107 CC2 changes. This comparison does not
measure consonants, whole words or the sound of filter transitions.

### Measuring pitch movement at several time scales

Run measure_pitch_scales.py with one or more pairs of alignment directory
and variant. Match vowels by reference index, centre a 24 ms pitch
analysis window every 4 ms and require every window to fit inside each
vowel. Reject the entire comparison if any version has an unvoiced
frame or a step of at least 180 cents inside the interval. Movement is
the absolute difference between the two endpoints. Curvature is the
absolute second difference at the left, centre and right frames.
Both quantities are in cents. The p90 column refers to curvature.

```sh
python3 sounds/speech/measure_pitch_scales.py \
    --entry "$work/v1-development-overtone" overtone
```

Across the 32 development passages, 947 comparable 8 ms intervals had
median curvature of 1.99 cents in the book and 4.08 in overtone. On
177 comparable 80 ms intervals, median movement was 121.16 and 71.07
cents respectively. The short and long measurements cover different
populations. Compare variants in a single invocation to share exclusions.

Keep overtone samples and compact phrase model JSON. The following
overrides change the MIDI compiler only. Glide gain sets a target for
the slope penalty from the average predicted step over up to 19 wheel
intervals. Wheel inertia penalizes squared second differences of the
wheel. Both preserve the hard sample selection limits. Long slope
instead modifies the text prediction for vowels longer than 85 ms.
It ramps to full strength at 140 ms, progressively straightening the
three knots and extending the glide around the predicted centre pitch.

| Development run | Model overrides | Median word dB | Median voiced cents | Impulse flags |
| --- | --- | ---: | ---: | ---: |
| overtone | none | 6.29 | 125.20 | 54 |
| longglide | glide_gain 2.4, wheel_damping 6 | 6.29 | 126.73 | 56 |
| wheelarc | glide_gain 1.5, wheel_inertia 7, gesture_gain 1.7 | 6.30 | 126.42 | 55 |
| softwheel | wheel_inertia 12, pitch_feedback 1.05, register_weight 0.518, gesture_gain 1.45 | 6.29 | 126.42 | 56 |
| longvowel | long_slope 1.15 | 6.27 | 122.83 | 61 |
| heldslope | long_slope 1.1, slope_onset_ms 130 | 6.27 | 123.71 | 54 |

Each development run reached 2,779 of 2,779 expected addresses and
30 ms median absolute duration error over 936 words. The first three
settings increased median curvature over 24 ms. Longvowel increased
80 ms movement from 71.07 to 108.77 cents against 121.16 recorded on
175 shared vowels. It also raised median maximum pitch step around
832 voiced joins from 23.00 to 24.31 cents. The /d/ in “and deep”
in 06-0033 still sounds weak.

For heldslope, delay the ramp to 130–185 ms. The 56 ms movement on
333 shared vowels changed from 54.92 to 68.55 cents (book 68.59).
At 80 ms, 173 shared vowels moved by 71.07 and 98.51 cents against
115.42 in the book. On 833 voiced joins, median maximum step changed
from 23.06 to 23.32 cents. Both runs had six isolated impulse flags
within 5 ms of aligned joins. Such flags also occur in natural audio
and require listening review. The short-scale problem remains. Over
8 ms, median curvature rose from 3.99 to 4.10 cents against 1.98.
Select heldslope for the reserved comparison.

```sh
python3 sounds/speech/measure_pitch_scales.py \
    --entry "$work/v1-development-overtone" overtone \
    --entry "$work/v1-development-heldslope" heldslope
python3 sounds/speech/compare_phase.py \
    --entry "$work/v1-development-overtone" "$work/overtone" \
    --entry "$work/v1-development-heldslope" "$work/heldslope"
```

On the twelve reserved passages (314 words), heldslope moved the
median 80 ms span on 75 vowels from 74.82 to 88.72 cents against
98.26 recorded. However, median curvature on these same vowels grew
from 43.53 to 49.62 cents against 31.92. At 236 jointly voiced joins
the p90 largest step grew from 53.51 to 59.86 cents. The word medians
were 6.12 dB, 101.87 cents on voiced frames and 30 ms. Comparable
pitch covered 1,892 of 2,224 frames (85.07%). Two new gaps and nine
extended gaps exceeded 35 ms. Five long pauses were missed and 14
isolated impulses require review. Keep overtone as the baseline.

All 853 attacks reached the expected addresses, with no early releases
in the serial simulation. All twelve MIDI replays were byte-identical
to their Python WAVs. The estimated playback size is 29,995,843 bytes.
The four-block streaming probe reproduced 3,560 messages with 94 ms
minimum margin following 2.10 s startup.

The contrast in 13-0039 remains clear on listening. The aligned word
“feel” lasts 260 ms versus 630 ms recorded. On a 20 ms pitch grid
starting 12 ms into each word its voiced peak is about 277 Hz versus
326 Hz recorded. This illustrates a missing emphasis and duration
contrast. Use inventory chapters for modelling it and keep these
measurements out of the compiler.

### Timing of content words between function words

Use the overtone planner to compare target lengths and selected source
intervals against the inventory chapters. Source intervals are measured
before pitch bends from the same word cuts used for MIDI timing.
The development and reserved chapters are excluded from training.
Focus here is a lexical heuristic. An isolated content word has a
function word or clause boundary on each side.

```sh
python3 sounds/speech/focus_duration.py "$work/four-books" "$work/overtone" \
    "$work/focus-intervals.json"
python3 sounds/speech/measure_word_pace.py "$work/overtone" \
    "$work/v1-development-overtone" overtone
```

Of 108,435 inventory observations, 12,129 were isolated multisyllabic
content words. For these the source was 28 ms shorter on average than
the book, while the target was 3 ms longer. Among 150 such development
words, target and rendered biases were -0.95 and -32.33 ms.
The development measure includes pitch bends and new alignments.

Set focus_ms in the compact phrase model. A scalar gives isolated
multisyllabic content words an allowance on their primary vowel before
sustain selection. A table uses three digits for vowel count (capped
at three), clause finality and isolation. Use fit(rows, True) on the
inventory JSON for focustime and fit(rows, False) for focusplus.
The second version clips negative adjustments to zero. Monosyllables
inside phrases were 28 ms too long in the median before bends. For
focusinside use only 100 and 101 at -28 ms and 201 and 301 at +32 ms.
All timing decisions are compiled into MIDI and require no new samples.

| Development model | Mean absolute duration error (ms) | Median mel dB | Voiced cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| overtone | 43.35 | 6.29 | 125.20 | 5 / 30 | 54 |
| primary32 (scalar 32) | 43.03 | 6.29 | 124.60 | 4 / 29 | 58 |
| focustime | 43.48 | 6.26 | 124.60 | 5 / 31 | 56 |
| focusplus | 43.48 | 6.32 | 123.71 | 5 / 32 | 60 |
| focusinside | 42.65 | 6.25 | 123.71 | 4 / 30 | 64 |

Across 936 words the median absolute duration error stayed at 30 ms.
Every expected key was selected (2,801, 2,791, 2,801 and 2,788 attacks
in the four new runs). Select focusinside for the twelve reserved
passages based on development mean absolute timing error and spectral
distance. Check the locations of the impulse flags separately.

```sh
python3 sounds/speech/measure_impulse_locations.py "$work/focusinside" \
    "$work/v1-evaluation/focusinside"
```

For 314 reserved words median spectral distance improved from 6.10
to 6.05 dB. Pitch error grew from 101.87 to 103.39 cents with 1,885
of 2,224 frames covered. Absolute duration error still had a 30 ms
median and the mean increased from 50.32 to 52.13 ms. The words were
6.39 s short in total. There were two new pauses and eight extensions
over 35 ms, plus five missed long pauses. The same four locations had
impulse flags within 5 ms of aligned joins, with 17 overall flags
versus 13. The proximity test cannot establish whether a flag is
audible or caused by a join. In 13-0039 “feel” is still 370 ms short.
Keep overtone as the baseline. Shortening internal monosyllables as
a group does not resolve the missing expressive holds.

All twelve MIDI files replayed identically. All 846 intended samples
were addressed and the serial timing simulation reported no premature
releases. The streaming test reproduced 3,519 messages with 75 ms
minimum lead after 2.10 s initialization. Estimated playback storage
was 29,995,856 bytes.

### Recurring clause patterns and expressive holds

Fit a small additive model to the difference between aligned inventory
word lengths and the existing duration planner. Patterns include
neighbouring word classes, word pairs, repeated words, preceding and
following contexts, clause position and the planned phone pace. At each
step select a pattern with at least 40 observations using the clipped
duration residual. Fit integer millisecond coefficients. During
inference bound corrections to -45 through +90 ms and 75–135% of the
original target. No alignment or recording is required at inference.

```sh
python3 sounds/speech/phrase_emphasis.py "$work/focus-intervals.json" \
    "$work/phrase-emphasis40.json"
```

The four folds group chapters by track number modulo four. Only the
additional residual model is refitted. Earlier models have already
seen these inventory chapters, so this is an internal diagnostic.
On 108,435 words the mean absolute planning error went from 39.347 to
38.842 ms. On 2,514 words with a predicted extension of at least 15 ms
it went from 55.409 to 52.261 ms. For the 5,552 shortenings of at least
15 ms it went from 58.405 to 53.329 ms. Refitting all inventory chapters
gave 254 terms and 2,733 bytes of compact JSON, reproducible byte for byte.

Merge that JSON into overtone's phrase model for recurring. For
stretchtext also set extension_gain inside phrase_emphasis to 1.75,
discarding negative corrections. Compare all 936 words in chapter 6.

| Model | Mean absolute rendered duration error (ms) | Median word dB | Voiced cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| overtone | 43.35 | 6.29 | 125.20 | 5 / 30 | 54 |
| recurring | 43.85 | 6.31 | 123.71 | 5 / 31 | 55 |
| stretchtext | 43.35 | 6.36 | 123.71 | 4 / 30 | 56 |

All 2,783 and 2,797 attacks respectively addressed the expected samples.
The prediction gain did not survive the full rendering pipeline. For
“years” in 06-0025 the predictor added 36 ms but the compiler selected
the same one-shot spanning four phones. There was no interior note
to sustain. The rendered word was still 150 ms short.

### Length alternatives for complete words

In a copy of overtone set pair_join_limit to 10 for vowelpair. When a
four-phone sample is too short and has two adjacent internal vowels,
try three matching diphones if the existing two-piece search failed.
Require distinct keys, voiced joins, no word boundary in the sample
and 30–250 ms remaining for sustain. Retain the original selection if
the worst join plus penalties exceeds the limit.

This changed three development passages. All 2,788 addresses matched.
In 06-0025 the shortfall on “years” fell from 150 to 120 ms but word
distance rose from 7.482 to 8.109 dB. The same word in 06-0044 was
previously on time and became 30 ms too long. The extra joins are
audible. Prefer retaining an intact recording.

Survey inventory words with at least three phones, measuring from
first to last phone centre. For 257 stored sequences, at least one
complete take is 50 ms longer than the stored interval. For 205 there
are five or more options. The four phones of “years” have 43 longer
examples. These counts precede checks on spectral quality and storage.

```sh
python3 sounds/speech/word_takes.py "$work/four-books" "$work/overtone" \
    "$work/longer-takes.json"
python3 sounds/speech/link_bank.py "$work/four-books" "$work/overtone" \
    "$work/overtone-vowel-usage.json" "$work/longtake120" \
    --count 120 --long-words --normalize --link-weight 4
```

Use the same normalized inventory profiles and replacement policy as
for whole250. Exclude function words and require five longer options,
ten inventory uses and three usable candidates after duration and
boundary screening. Score around the 40th percentile of the longer
takes. Set word_mask to zero to prevent cross-word use. The compiler
can choose between different lengths based on the input text.

On chapter 6 the 48 extra recordings appeared ten times, with seven
distinct takes. The 120 extra recordings appeared 33 times with 20
distinct takes. Storage was 29,991,756 and 29,990,054 bytes respectively.
All 2,777 and 2,781 expected keys were reached. Median spectral distance
was 6.30 and 6.29 dB. Both banks retained the 30 ms duration median.
Impulse flags numbered 54 and 63. Vowel splices fell from 1,005 to
998 and 993. The larger bank improved the duration shortfall on
“years” in 06-0025 from 150 to 50 ms and the distance from 7.482
to 6.974 dB. In 06-0044 it overshot by 110 ms, up from zero.

Beware of word boundary instability. In 06-0006, the aligner shortened
“unbending” by 200 ms between overtone and longtake120. All attacks
from “was” through “unbending” used the same takes about 26 ms later.
Normalized waveform correlation on 120 ms windows centred at the old
word boundaries 2.73, 3.19, 3.32 and 3.86 s peaked at lags of 26.03,
25.06, 25.56 and 26.03 ms respectively (correlations 0.887–0.975).
This change in measured word duration is not supported by the audio.

On the twelve reserved passages longtake120 reduced vowel splices from
284 to 273 and total word shortfall from 6.00 to 5.76 seconds. Median
word onset error improved from 250 to 240 ms, while spectral distance
rose from 6.10 to 6.14 dB. Voiced pitch error was 101.87 cents on
1,880 of 2,224 comparable reference frames. Median absolute duration
error stayed at 30 ms. Two pauses were new, nine extended by over
35 ms and five long pauses were missed. Twelve isolated flags included
three within 5 ms of joins. All twelve saved MIDI performances replayed
identically, all 848 attacks matched and no early releases occurred in
the serial simulation. Streaming reproduced 3,603 events with 95 ms
minimum lead after 2.09 s startup. Keep overtone as the baseline.

### Independent boundary and harmonic checks

Compare two synthesized runs with identical reference intervals.
At each boundary search within 250 ms of the proposed location for
a matching 120 ms waveform from the first render. Require normalized
correlation of at least 0.85, a margin of 0.10 against peaks farther
than 12 ms away and reverse agreement within 1 ms. Reject silence.
The difference in start and end displacements estimates duration
change. This diagnostic does not alter either alignment or metric.

```sh
python3 sounds/speech/audit_word_boundaries.py \
    "$work/v1-development-overtone" "$work/v1-development-longtake120" \
    --csv "$work/longtake120-boundaries.csv"
```

Both ends matched on 629 of 936 words. Of 40 reported changes of
at least 30 ms only eight passed the waveform check at both ends.
Three of those eight had at most 5 ms of waveform duration change.
For “proud” in 06-0006 the aligned change was +150 ms and the waveform
estimate was -0.98 ms. The adjacent “unbending” failed the reverse
check, so no automated conclusion is available for it. Repeated
waveforms and changes to the recording itself can prevent comparison.

Set phase_colour to 4 or 15 in compact copies of overtone's phrase
model. The compiler adds a penalty for sudden changes of normalized
harmonic magnitudes to the existing trigger search. It uses the mean
plus maximum squared Hellinger distance over four successive pairs
of two-cycle windows. Only MIDI note timing changes directly. Later
pitch and breath feedback still use the resulting provisional audio.
For independent measurement, compare gain-normalized log-mel spectra
of the final WAVs at five positions 5 ms apart around the same joins.

```sh
python3 sounds/speech/compare_phase.py --colour \
    --entry "$work/v1-development-overtone" "$work/overtone" \
    --entry "$work/v1-development-colour4" "$work/colour4" \
    --entry "$work/v1-development-colour15" "$work/colour15"
```

Across 829 jointly voiced development joins the median largest mel
step was 2.137, 2.110 and 2.116 dB respectively. Median curvature was
1.895, 1.891 and 1.869 dB. On 936 words the median spectral distance
was 6.29, 6.31 and 6.28 dB. Both variants selected all 2,779 expected
keys. In colour15, four of eight aligned duration changes of at least
30 ms had both ends matched and all four were within 5 ms of unchanged.
The improvement in “mother's” (06-0027) and regression in “machine”
(06-0090) were subtle on listening.

On 235 shared voiced joins in the twelve reserved passages, colour15
reduced the median maximum mel step from 2.169 to 2.158 dB. The p90
largest pitch step rose from 50.80 to 52.81 cents. Across the 314
words the median distance rose from 6.10 to 6.13 dB, pitch error fell
from 101.87 to 100.39 cents and duration error stayed at 30 ms. Pitch
coverage was 1,882/2,224 frames. Two pauses were new, eight extended
by over 35 ms and five long gaps were missed. Twelve impulse flags
remain. Keep overtone as the baseline.

All 853 sample addresses matched, all twelve MIDI replays were
byte-identical to their Python renders and the serial simulation
reported no premature releases. Streaming reproduced 3,550 messages
with 99 ms minimum lead after 2.07 s initialization. Estimated playback
storage was 29,995,823 bytes.

### Recurrent clause prediction

The optional clause_net runs in text-to-MIDI after the five-word
predictor and phrase contrast. Each word supplies 29 text features,
including grammatical word groups, syllable and duration estimates,
predicted pitch, position and punctuation. Two recurrent tanh layers
with 16 units scan the current clause in opposite directions. They
reset at every clause. A linear readout produces log duration and
pitch adjustments limited to ±0.22 and ±180 cents. Only the compiler
uses the model. The playback files still contain ordinary MIDI.

```sh
python3 sounds/speech/clause_net.py collect "$work/four-books" \
    "$work/overtone" "$work/clause-words.npz"
python3 sounds/speech/clause_net.py fit "$work/clause-words.npz" \
    "$work/clause-net.json"
python3 sounds/speech/clause_net.py fit "$work/clause-words.npz" \
    "$work/clause-book.json" --book 0
```

Collect the planned features before unit selection. Measure inventory
word duration from the aligned text and pitch from voiced vowel centres.
Mask missing observations and punctuation gaps. Discard clips containing
unknown words. The matrix holds 108,830 words in 14,772 clauses from
108 inventory chapters. Select the epoch on track numbers divisible by
five (20 chapters, 22,793 planned words). This partition only tests the
new correction. Earlier planner components saw these inventory chapters.
The twelve reserved passages remain outside all training stages.

Score quantized parameters at each epoch with the mean of the relative
absolute errors of both outputs. On the four-book validation subset,
mean absolute log duration error went from 0.15935 to 0.15860 and mean
pitch error from 152.60 to 150.88 cents at epoch 21. For Frankenstein
only, log duration error went from 0.14607 to 0.14535 and pitch error
from 140.05 to 136.81 cents at epoch 23. Refit on all eligible chapters
of the selected books. Store each tensor as signed bytes with its own
scale. The four-book settings occupy 2,399 bytes of compact JSON.

Merge clause-net.json into a copy of overtone's phrase-model.json for
clausenet. Set duration to 0 inside clause_net for clausepitch. Use
clause-book.json for clausebook. For clausearc use the four-book model
with preserve_range true. Subtract the mean adjustment and compensate
for reduced pitch spread with a gain capped at 1.5, keeping the
180-cent correction limit. Use compact JSON separators for every run.

| Chapter 6 run | Median word dB | Voiced cents | Mean absolute word duration error (ms) | Generated word pitch SD (cents) | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| overtone | 6.29 | 125.20 | 43.35 | 178.25 | 54 |
| clausenet | 6.28 | 121.11 | 43.00 | 160.41 | 65 |
| clausepitch | 6.28 | 123.27 | 43.45 | 162.49 | 67 |
| clausebook | 6.28 | 125.20 | 43.80 | 153.34 | 67 |
| clausearc | 6.29 | 121.11 | 43.11 | 177.57 | 49 |

On all four runs the median word duration error was 30 ms. All 2,769,
2,779, 2,802 and 2,769 expected attacks respectively selected the
correct samples. Clausearc had four new gaps and 29 extensions over
35 ms. It retained the baseline's pitch spread most closely and had
the fewest impulse flags, so use it for the reserved comparison.
The four-book parameter file was byte-identical on a second training run.

On the twelve reserved passages the median spectral distance stayed
at 6.10 dB and the median absolute duration error at 30 ms. Voiced
pitch error rose from 101.87 to 104.33 cents. Coverage was 1,874 of
2,224 reference frames. Two pauses were new and eight extended by
over 35 ms. Five long pauses were missed. Twelve isolated impulse
flags included four within 5 ms of joins. Total word shortfall grew
from 6.00 to 6.50 s. In 13-0039 “feel” lasts 270 ms against 630 ms
recorded. The delivery still sounds rushed. Keep overtone as the
baseline.

All 848 triggers addressed their intended samples. The serial timing
simulation had no early releases. Each MIDI replay matched its
Python WAV byte for byte. The streaming test reproduced 3,504 messages
with 93 ms minimum lead after 2.09 s initialization. Estimated playback
storage including the model was 29,998,225 bytes.

### Spectral and level motion within one-shot regions

Compare 23 ms Hann windows in the prepared PCM with the corresponding
inventory recording. Approximate the source clock by linear interpolation
between the two outermost phone centres. The actual source interval can
differ from the stored one. Omit loops, inhalations and the outer 18 ms.
Retain pairs above -45 dBFS whose nearest anchors have the same phone
family. Measure the standard deviation across 28 gain-normalized log-mel
bands after one-bin Gaussian smoothing. Also measure absolute RMS change.

```sh
python3 sounds/speech/take_motion.py "$work/four-books" "$work/overtone"
python3 sounds/speech/restore_motion.py "$work/overtone" "$work/takemotion" \
    --corpus "$work/four-books" --depth .85
python3 sounds/speech/restore_motion.py "$work/overtone" "$work/selfmotion" --depth .7
python3 sounds/speech/restore_motion.py "$work/overtone" "$work/takelevel" \
    --corpus "$work/four-books" --depth 1 --level-only
```

For 12,524 vowel pairs 20 ms apart on the stored clock, median spectral
change was 3.076 dB in the source and 2.321 dB in overtone. Takemotion
restores part of the short-term difference from the source after removing
a 24 ms Gaussian trend. Selfmotion increases local variation in the
stored spectrum itself. Both preserve frame power during spectral shaping.
Takelevel restores the relative RMS trajectory with a scalar envelope.
Keep corrections within ±6 dB and retain the original cut edges and
all looped samples. No runtime processing or new MIDI controls are needed.

For the MIDI replays compare frames 10 ms either side of aligned vowel
centres, retaining 789 common vowels of at least 45 ms. Here both
intervals have the same physical duration. The source column below
measures movement in the actual spoken development text, independent
of the bank inventory.

| Model | Source spectral change (dB) | Replay change (dB) | Difference of change vectors (dB) | Median word dB | Voiced cents |
| --- | ---: | ---: | ---: | ---: | ---: |
| overtone | 2.572 | 1.871 | 2.871 | 6.29 | 125.20 |
| takemotion | 2.572 | 1.992 | 2.903 | 6.36 | 123.27 |
| selfmotion | 2.572 | 1.991 | 2.909 | 6.47 | 124.60 |
| takelevel | 2.572 | 1.903 | 2.856 | 6.25 | 123.71 |

```sh
python3 sounds/speech/take_motion.py \
    --entry "$work/v1-development-overtone" overtone \
    --entry "$work/v1-development-takemotion" takemotion \
    --entry "$work/v1-development-selfmotion" selfmotion \
    --entry "$work/v1-development-takelevel" takelevel
```

All 2,780, 2,780 and 2,779 respective attacks reached the expected
addresses. Takelevel changed 2,674 samples. At 73 initial stops the
mean absolute activity timing error fell from 17.67 to 17.12 ms.
It had 58 impulse flags versus 54 baseline, including seven within
5 ms of joins. Select takelevel for the reserved evaluation.

On the twelve reserved passages takelevel reached 6.04 dB, 99.67
cents and 30 ms against 6.10 dB, 101.87 cents and 30 ms for overtone.
Pitch coverage was 1,878 of 2,224 frames. The word distance median
improved on five passages, worsened on six and tied on one. Two pauses
were new, nine extended by over 35 ms and five long gaps were missed.
The generated words were 6.03 s short overall. Eleven impulse flags
included four within 5 ms of joins. On 253 matched vowels, level
motion increased from 1.088 to 1.185 dB against 0.814 dB recorded.
The metallic quality remains audible in 22-0016.

The selected sample in 22-0030 changed from 2701 to 2702 at one note.
Exclude that passage only for the identical-sequence join diagnostic.
On 217 mutually voiced joins in the remaining eleven passages, the
p90 largest pitch step rose from 51.91 to 60.77 cents. Retain takelevel
as a comparison bank for source dynamics and keep overtone as the
continuity baseline. The pooled improvement alone is inconclusive.

All 853 attacks addressed the intended samples and all twelve MIDI
replays reproduced the WAVs byte for byte. There were no early releases
in the serial simulation. Streaming reproduced 3,554 messages with
89 ms minimum lead after 2.13 s initialization. Estimated playback
storage was unchanged at 29,995,805 bytes.

### Intact voice control and serial transport

```sh
python3 sounds/speech/playback_control.py "$work/four-books" "$work/overtone" \
    "$work/v1-development-overtone/midi/06-0033--overtone.mid" "$work/playback-control"
```

The control uses inventory audio 01-0000 and an unrelated development
wheel curve. It measures playback only. The 113 adjacent pieces add to
the original PCM before playback. Internal cuts use rising and falling
zero crossings. The offline 64-tap Lanczos reference shares the exact
integrated wheel phases with the eight-tap player. The active-frame
mel shape error at p95 was 0.089 dB between interpolators. Comparing
retriggered pieces with continuous eight-tap playback gave 0.077 dB,
rising to 1.331 and 1.834 dB when alternate starts were delayed by
11 and 44 frames. These controlled delays test sensitivity. They are
not a distribution of actual hardware jitter or a word-level score.

For dinvoice copy overtone and set `din_schedule` to true in
phrase-model.json. Reserve 43 frames per three-byte channel message
at 44.1 kHz. Work backwards from note attacks, then enforce forward
spacing even when a burst cannot fit. Preserve message order across
controller resets, retriggers and releases. This models a dedicated
31.25 kbit/s connection with no interleaved traffic.

```sh
python3 sounds/speech/measure_wire.py "$work/dinvoice" "$work/v1-development-dinvoice"/midi/*.mid
python3 sounds/speech/measure_wire.py "$work/dinvoice" "$work/v1-evaluation/dinvoice"/*.mid
python3 sounds/speech/check_stream.py "$work/dinvoice" "$work/dinvoice-stream" --long-first
```

The two sets retained every message payload and all 2,779 and 853
attack times. Of 95,520 and 30,338 messages, 11,168 and 3,465 moved
by at most 103 and 86 frames respectively. Simulated attack waits
above 0.5 ms fell from 250 and 88 to zero. Neither set incurred early
releases. Development medians were 6.30 dB, 124.90 cents and 30 ms.
The twelve reserved passages reached 6.09 dB, 101.87 cents and 30 ms
with 1,881 of 2,224 comparable frames. Two gaps were new and eight
extended by over 35 ms. Five long gaps were missed. Twelve impulse
candidates remain. All twelve file replays matched byte for byte.
The bank estimate is 29,995,825 bytes. In 13-0039 the breath after
"know" remains absent and "I feel she was innocent" is rushed.

All four long-first stream probes reproduced the captured MIDI as
identical PCM. After process initialization the first block took
461, 379, 373 and 364 ms including pipe delivery. The first run
missed the 450 ms lead by 11 ms. Startup latency remains unqualified.

### Reusing transition tails for vowel sustain

```sh
python3 sounds/speech/transition_sustain.py "$work/dinvoice" "$work/tailhold"
```

For tailfive add `transition_repeats: 5` to a copy of the tailhold phrase
model. Both banks set 180 additional loop points in existing full-rate
samples. Each restart has at least 0.98 normalized waveform similarity
over 6 ms, including the penalty for unequal power. Tailfive subtracts
the existing source tail from the available repeat budget. If the word
needs a longer hold, try a separate vowel with compatible neighbours
first. Pitch bends and release envelopes affect the audible repeat count.

| Development bank | Bytes | Attacks | Separate nuclei | Median dB | Median cents | Mean absolute word error (ms) | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dinvoice | 29995825 | 2779 | 292 | 6.30 | 124.90 | 43.34 | 49 |
| tailhold | 29999242 | 2656 | 169 | 6.34 | 123.71 | 43.46 | 57 |
| tailfive | 29999265 | 2749 | 262 | 6.32 | 126.42 | 43.26 | 53 |

Across 936 words median absolute duration error stayed at 30 ms.
All attacks selected the expected keys without early releases in
the DIN simulation. The longer holds reduced the number of joins
but increased spectral error and impulse flags. Keep these loop
points experimental.

### Verb pronunciation from preceding text

For verbvoice enable `verb_forms` in a copy of dinvoice. An infinitive
marker, modal or auxiliary can select a British base form before
sample search. Participles of "read" keep the short vowel. Ambiguous
contexts fall back to the existing catalogue. These are local rules
and cannot resolve every use of "to" or every sense of a verb.

In chapter 6 the inventory default for "read" used /ɛ/ in all three
base-form contexts. Listening to 06-0052 revealed this error. Treat
these development cases as regressions. On "did not read", "continued
to read" and "began to read" the new planner uses /iː/. Word spectral
distances changed from 11.244, 12.560 and 8.747 dB to 5.703, 7.564 and
8.498 dB. The word in 06-0070 remains 170 ms short. In "must record"
the distance fell from 8.549 to 7.006 dB. Across all development words
the mean fell from 6.585 to 6.575 dB and the median rose from 6.30 to
6.31 dB. All 2,782 notes addressed the intended samples. The estimated
bank size is 29,995,843 bytes.

All twelve reserved MIDI and Python WAV files were byte-identical
to dinvoice after recompilation from text. These passages provide no
independent evidence for the new verb rules.

### Low-frequency power at vowel joins

Measure the largest 5 ms change in each of five bands across a 20 ms
interval around the splice. For comparison use both contributing
inventory recordings at their original source anchors. These are
uncut controls, with their original pitch, duration and recording
levels. They estimate natural motion within a vowel. The comparison
does not isolate the effect of cutting from all other processing.

```sh
python3 sounds/speech/join_bands.py "$work/four-books" "$work/verbvoice" \
    "$work/v1-development-verbvoice"
python3 sounds/speech/anchor_power.py "$work/verbvoice" "$work/edgepower"
python3 sounds/speech/anchor_power.py "$work/verbvoice" "$work/edgetilt" --tilt 1.5
python3 sounds/speech/compare_phase.py --colour --unchanged-pairs \
    --entry "$work/v1-development-verbvoice" "$work/verbvoice" \
    --entry "$work/v1-development-edgepower" "$work/edgepower" \
    --entry "$work/v1-development-edgetilt" "$work/edgetilt"
```

For lowmotion set phase_low_band to 0.08 in a compact copy of
verbvoice's phrase model. This option penalizes low harmonic power
steps in the MIDI onset search. Edgepower instead changes the stored
one-shots. Fit the median power for each vowel on the bank itself,
11 ms inside each edge. Smooth bass and lower midrange differences
over 35 ms. Edgetilt also reduces bass and lifts treble near the splice.
Both banks change 1,541 samples and retain the 29,995,843 byte budget.

| Development | Median peak step 80–450 Hz (dB) | 450–1100 Hz (dB) | Word spectrum (dB) | Pitch (cents) | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncut controls for verbvoice | 0.64 | 1.31 | | | |
| verbvoice | 2.11 | 3.31 | 6.31 | 125.20 | 49 |
| lowmotion | 1.97 | 3.17 | 6.29 | 123.71 | 58 |
| edgepower | 1.88 | 2.98 | 6.27 | 124.60 | 52 |
| edgetilt | 1.77 | 2.80 | 6.29 | 124.60 | 52 |

The two band columns cover 421 direct joins per variant. The word
medians cover 936 words, with 30 ms median absolute duration error
throughout. Every variant addressed all 2,782 intended notes. Six
sample choices differed between edgepower and verbvoice. On the 796
jointly voiced joins with unchanged adjacent samples across verbvoice,
edgepower and edgetilt, p90 broadband level step fell from 1.206 to
0.968 and 0.905 dB. The corresponding p90 pitch steps were 50.42,
49.35 and 50.47 cents. In 06-0006 the phrase containing "poverty"
still sounds rushed.

Select edgepower for the reserved check based on development word
distance and level steps. At direct joins the low-band median fell
from 2.36 to 2.08 dB against 0.54 dB recorded. The new selection used
one fewer note in 13-0030. Exclude only that passage from the paired
join comparison. Across 207 remaining jointly voiced unchanged joins
the p90 maximum level step fell from 1.237 to 0.951 dB and the p90
maximum pitch step fell from 50.50 to 47.07 cents.

All twelve reserved passages together reached 6.12 dB, 100.39 cents
and 30 ms, with 1,881 of 2,224 comparable frames. Two new gaps and
nine extensions exceeded 35 ms. Five long gaps were missed. The
impulse screen flagged 16 locations compared with 12 for dinvoice.
Five flags appeared and one disappeared within a 5 ms matching radius.
Only one added flag was within 5 ms of an identified join, in "lay"
at 0.33297 s in 22-0070. The two overlapping voices contributed
peak absolute second differences of 353 and 1,029 PCM units within
half a millisecond of that location, with 1,380 combined. This does
not establish an audible click. Retain the bank as an experiment
because level continuity improved while whole-word spectral distance
and the number of flags increased.

All twelve MIDI replays matched the Python WAVs byte for byte. All
852 attacks selected the intended keys, with no early releases or
extra serial queueing. After startup the long-first streaming probe
had 87 ms of lead and replayed 3,530 messages identically.

### Recovering recorded waveform detail

```sh
python3 sounds/speech/take_alignment.py "$work/four-books" "$work/verbvoice"
python3 sounds/speech/take_blend.py "$work/four-books" "$work/verbvoice" "$work/takeblend"
python3 sounds/speech/take_blend.py "$work/four-books" "$work/verbvoice" "$work/takeair" --upper
```

Start with the linear source clock between the stored anchors. Match
12 ms windows every 4 ms at 11,025 Hz. Select a continuous offset path
within ±7 ms by dynamic programming with a quadratic penalty on changes.
On 70,645 internal windows the number above 0.8 normalized correlation
rose from 43,747 to 54,879. This is an in-sample alignment score and
can include ambiguous matches one pitch period apart.

Blend half the gain-matched signal into well-correlated interiors
of one-shots. Keep the cuts, loops, metadata and address map intact.
Takeair uses only the high-frequency part of the correction. Across
798 matched development vowels the median change in spectral shape
over 20 ms rose from 1.891 dB to 1.972 and 1.933 dB respectively
against 2.590 dB in the audiobook. Distances between the change vectors
grew from 2.869 dB to 2.886 and 2.888 dB. The two banks changed 2,599
and 2,598 recordings. Impulse flags rose from 49 to 65 and 70.
The median word error rose from 6.31 dB to 6.40 and 6.33 dB.
Discontinue both blends.

### Measuring successive cycles near splices

For each matched vowel of at least 45 ms with a usable pitch at
the centre, subtract the waveform one local period later across
a 16 ms window. Use fractional delay interpolation in three bands
(90–1000, 1000–3000 and 3000–7500 Hz). Express the difference energy
relative to the sum of both energies in dB. More negative residuals
indicate more similar cycles. The last three columns give relative
band levels referenced to the low band. Compare the same book vowel
and splice category across all runs. A centre within 10 ms of a splice
is direct or held according to whether a looped sample participates.
Near is between 10 and 20 ms. Away is at least 20 ms from any detected
join. This stratification is descriptive. Vowel type and context may
also differ across categories.

For cyclevoice set phase_cycle to 4 in the compact verbvoice phrase
model. Use the best normalized autocorrelation after five-sample
smoothing at the MIDI trigger search rate. The resulting residual
penalty affects only the text compiler. The independent measurement
below uses the final rendered speech at full sample rate.

```sh
python3 sounds/speech/cycle_residual.py \
    --entry "$work/v1-evaluation/dinvoice" python --bank "$work/dinvoice" \
    --entry "$work/v1-evaluation/cyclevoice" python --bank "$work/cyclevoice"
```

Use dinvoice's alignments for the baseline since its reserved WAVs
and MIDI files are byte-identical to verbvoice. On 137 shared vowels
away from joins, median low-band cycle residuals were -21.67 dB in
the recording, -21.68 in dinvoice and -21.67 in cyclevoice. For 39
direct joins these were -21.43, -11.21 and -12.33 dB. For 19 held
joins they were -23.55, -12.14 and -13.17 dB.

The 936 development words reached 6.29 dB, 126.42 cents and 30 ms
with 46 impulse flags and four new gaps. The reserved 314 words
reached 6.17 dB, 98.95 cents and 30 ms with 1,886 of 2,224 comparable
frames. Two new gaps and eight extensions exceeded 35 ms. Five long
gaps remained missing and 15 impulses were flagged. Word spectral
distance and flags regressed on the reserved chapters. All twelve
file replays were byte-identical and all 853 notes selected the correct
samples. Simulated serial queueing was zero without early releases.
Storage was 29,995,859 bytes. Two streaming probes reproduced the
MIDI audio. First-block delivery took 704 and 365 ms after startup,
missing the 450 ms lead once.

### A shared recorded cycle on one-shot edges

```sh
python3 sounds/speech/vowel_bridge.py "$work/verbvoice" "$work/bridgepulse"
python3 sounds/speech/vowel_bridge.py "$work/verbvoice" "$work/bridgebass" --low-only --depth .8
python3 sounds/speech/cycle_residual.py \
    --entry "$work/v1-development-verbvoice" verbvoice --bank "$work/verbvoice" \
    --entry "$work/v1-development-bridgepulse" bridgepulse --bank "$work/bridgepulse" \
    --entry "$work/v1-development-bridgebass" bridgebass --bank "$work/bridgebass"
```

Select one inventory loop per vowel near 214 Hz and average its
periods. Rotate the resulting pulse to match each one-shot 4–16 ms
inside the vowel. Blend it into the edge only for correlations of
at least 0.55. Leave the stored loops and cut polarities unchanged.
Bridgepulse mixes 60 percent of this template near the centre.
Bridgebass limits the correction to low frequencies at 80 percent
depth. Each modified 1,419 recordings with identical allocation.

Across 129 direct joins matched to the same book vowels, the median
low-band residual changed from -11.04 dB to -13.04 and -13.36 dB
against -21.66 dB recorded. Relative upper band level fell from
-23.83 to -26.91 dB with bridgepulse and reached -23.07 dB with
bridgebass against -23.41 dB recorded. The word medians were 6.31
and 6.33 dB, both with 124.60 cents and 30 ms. The impulse counts
of 58 and 54 exceed the 49 in verbvoice. All 2,783 and 2,781 notes
selected the intended addresses. In 06-0033 the phrase "although
she was lively and animated" remains mechanical. Keep the waveform
templates experimental.

### Extending the overlap within already allocated sample pages

```sh
python3 sounds/speech/long_overlap.py "$work/verbvoice" "$work/foldfade"
python3 sounds/speech/cycle_residual.py \
    --entry "$work/v1-development-verbvoice" verbvoice --bank "$work/verbvoice" \
    --entry "$work/v1-development-foldfade" foldfade --bank "$work/foldfade"
python3 sounds/speech/cycle_residual.py \
    --entry "$work/v1-evaluation/dinvoice" python --bank "$work/dinvoice" \
    --entry "$work/v1-evaluation/foldfade" python --bank "$work/foldfade"
```

For each voiced vowel edge find the strongest repeat near its stored
pitch in a window 3–11 ms inside the cut. Require a normalized match
of at least 0.82. Divide unused frames in the last allocated PCM page
between eligible edges. Fold two interior periods with complementary
Hann weights, then extrapolate into the available space, blending with
the original near the anchor. Apply a wider raised cosine fade and trim
to a rising crossing. Reverse the operation for falling releases. Keep
the interval between anchors, both MIDI address fields, the original
storage rate and all looped samples. The maximum half-width is 10 ms.

A preliminary single-period extrapolation created sharp changes at
the wrap point. Compare the largest absolute second difference within
one sample of the first wrap before the anchor with its 95th percentile
over the 10 ms inside the anchor. The p99 ratio was 4.35 across 1,166
edges with the single cycle and 0.94 across 1,111 with the fold.
The maxima were 8.55 and 1.54. These populations differ because the
available zero crossings change. The final builder uses the fold.

Foldfade extended 1,012 of 2,880 regions by a median of 2.70 ms per
changed sample. PCM allocation remained 28,191,504 bytes. Metadata
grew by six bytes. The total including the catalogue reserve was
29,995,849 bytes. On 936 development words the medians were 6.26 dB,
123.71 cents and 30 ms, with 50 impulse candidates and five new gaps
over 35 ms. All 2,782 notes addressed their intended regions.

Across the twelve reserved passages low-band cycle residual for 39
paired direct joins changed from -11.29 to -12.38 dB against -22.13 dB
recorded. On 19 held joins it changed from -13.12 to -13.62 dB against
-23.55 dB. The change is subtle in "the mountains of our own country"
in 22-0080. The whole-word medians were 6.09 dB, 103.39 cents and
30 ms with 1,871 of 2,224 comparable voiced frames. Two new gaps and
eight extensions exceeded 35 ms. Five long gaps were missing. The
screen flagged 14 potential impulses against 12 in dinvoice. Keep
foldfade experimental because the gain in periodicity came with lower
pitch coverage, higher pitch error and additional impulse flags.

The twelve MIDI replays reproduced Python PCM byte for byte. All 853
notes selected their intended samples without early releases or
simulated serial queueing. The long-first streaming probe reproduced
3,563 messages with 53 ms of lead after initialization.

### Signed movement within a vowel

```sh
python3 sounds/speech/vowel_direction.py "$work/four-books" "$work/verbvoice" \
    "$work/vowel-direction.npz" --fit "$work/vowel-direction.json"
python3 sounds/speech/vowel_direction.py "$work/four-books" "$work/verbvoice" \
    "$work/vowel-direction.npz" --reuse --rise-weight 4 --fit "$work/rising.json"
```

Match the inventory text planner's vowels to the four books, excluding
all reserved chapters. On 81,894 voiced vowels estimate the F0 change
from 23 to 77 percent of the vowel and the middle pitch relative to
the endpoints. Features include the predicted word register, both
neighbouring registers, predicted duration, lexical stress, word classes
and flanking phones. Quantize robust ridge coefficients to quarter cents.
During training, checking the regression on 16,852 vowels from inventory
tracks divisible by five gave a median movement error of 46.0 cents.
Other components of the planner have seen these tracks. Use this only
as a regression diagnostic. Refit the coefficients on the full inventory.

For signedpitch set vowel_direction in the compact verbvoice phrase
model to the contents of vowel-direction.json. For risepitch use
rising.json. The second fit weights upward examples by up to four
and contributes only when it predicts an ascent. For steerpitch also
set direction_feedback to 1.3. Use the provisional MIDI render to
measure the remaining step error across planned vowel intervals.
Apply a smoothed symmetric wheel correction while keeping the existing
sample selection guards. The training archive and book alignments
are unnecessary at inference.

```sh
python3 sounds/speech/measure_direction.py \
    --entry "$work/v1-development-verbvoice" verbvoice \
    --entry "$work/v1-development-signedpitch" signedpitch \
    --entry "$work/v1-development-risepitch" risepitch \
    --entry "$work/v1-development-steerpitch" steerpitch
```

Require voiced measurements at all three positions and exclude
adjacent jumps of 350 cents or more. Compare the same 610 book vowels
across all four renders. Count directions for recorded steps of at
least 80 cents in absolute value. A small step with the right sign
still counts, so report magnitude error separately.

| Development | Correct rises / 31 | Correct falls / 213 | Median absolute step error (cents) | Step correlation | Word distance (dB) | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| verbvoice | 4 | 193 | 62.72 | 0.121 | 6.31 | 49 |
| signedpitch | 8 | 191 | 62.91 | 0.148 | 6.30 | 54 |
| risepitch | 10 | 190 | 61.48 | 0.156 | 6.27 | 51 |
| steerpitch | 9 | 191 | 59.49 | 0.159 | 6.28 | 53 |

All three candidates selected 2,782 correct addresses. None had an
early release or extra queueing on simulated DIN MIDI. In 06-0025
the final vowel of "sister" rises 94 cents in the recording, falls
53 cents in verbvoice and rises 73 cents in steerpitch. The difference
is subtle on listening. In "amongst" in 06-0106 a one-cent rise still
misses nearly all of the recorded 131-cent rise.

Select steerpitch for the reserved comparison based on median movement
error and step correlation. Dinvoice has the same reserved recordings
as verbvoice and provides the corresponding complete alignments.

```sh
python3 sounds/speech/measure_direction.py \
    --entry "$work/v1-evaluation/dinvoice" python \
    --entry "$work/v1-evaluation/steerpitch" python \
    --csv "$work/v1-evaluation/steerpitch/result/vowel-direction.csv"
```

Among 195 shared vowels across all twelve passages the median absolute
step error fell from 57.26 to 54.81 cents and the correlation rose
from 0.149 to 0.208. The arch error rose from 20.99 to 21.33 cents.
Both versions got only one of the five clear rises right. Correct
falls increased from 76 to 77 out of 79. Five rises provide little
evidence for generalization. The candidate had 198 eligible vowels
against 203 in dinvoice.

Over 314 words the medians were 6.06 dB, 101.87 cents and 30 ms.
Pitch coverage was 1,882 of 2,224 frames. Two new gaps and eight
extensions exceeded 35 ms and five long pauses were missed. Impulse
flags rose from 12 to 15. The playback budget was 29,997,316 bytes.
All 853 notes selected their intended samples and all twelve MIDI
files replayed identically. Serial MIDI simulation showed no extra
queueing or premature releases. The stream test reproduced 3,555
messages and had 99 ms of lead after startup.

### Tracing isolated impulses to inventory recordings

```sh
run="$work/v1-evaluation/steerpitch"
python3 sounds/speech/trace_impulses.py "$work/four-books" "$work/steerpitch" \
    "$run" "$run/result/burst-contrast.csv"
python3 sounds/speech/source_bursts.py "$work/four-books" "$work/steerpitch" \
    "$work/matchburst" --match
```

The trace checks PCM replay against MIDI, separates the second difference
by sounding note and maps the dominant note back through the pitch clock.
It searches the uncut inventory for a correlated local waveform. The
search allows variation in playback speed. A high correlation supports
attribution but cannot establish whether a person hears a click.

Of 15 nonperiodic flags in the reserved steerpitch render, 14 matched
inventory at correlation 0.8 or higher. Seven of those had over 1.5 dB
more burst contrast in storage than in the inventory recording. None
was within 3 ms of the dominant note's own boundaries.

The bank builder scans the inventory independently of the trace. Skip
loops and inhalations. Compare 0.5 ms high-frequency power to the louder
flank in a 5 ms window. For matches at correlation 0.75 or above, leave
1.5 dB of headroom over the recording. Target at most 6 dB reduction.
Use seven bisection steps to set the strength of a 0.26 ms Gaussian
attenuation envelope with a maximum weight of 0.75. Preserve endpoints.
The weight limit can leave residual excess. This changes 332 stored
samples. Playback uses the same MIDI controls as steerpitch.

Across 936 development words, impulse flags fell from 53 to 43. Median
distance and pitch error stayed at 6.28 dB and 126.73 cents. Duration
error stayed at 30 ms. Gaps extended by over 35 ms rose from 30 to 31.
On 843 paired consonants the mean absolute
4–10 kHz burst contrast error rose from 2.407 to 2.427 dB.

Across 314 reserved words, flags fell from 15 to 11, with ten inventory
matches. The separate contrast error rose from 2.686 to 2.690 dB over
259 consonants. The medians remained 6.06 dB, 101.87 cents and 30 ms.
Pitch coverage was 1,884 of 2,224 frames. Two new pauses and eight
extensions exceeded 35 ms. Five long pauses were missed. In 13-0019
the change on "thought" was subtle and the rhythm remained conspicuous.

All twelve MIDI files reproduced their WAVs byte for byte. All 853
attacks selected the intended sample. Serial simulation found no
extra queueing or early release in 30,291 messages. The long-first
stream reproduced 3,560 messages with 10 ms minimum lead after a
2.85 s startup in one run. Playback required 29,997,316 bytes.

### Routing consonants through the parallel filter

```sh
python3 sounds/speech/measure_filter_transfer.py "$work/matchburst" \
    "$work/v1-development-matchburst" matchburst --family C
python3 sounds/speech/measure_filter_transfer.py "$work/matchburst" \
    "$work/v1-development-matchburst" matchburst --family C \
    --compare "$work/v1-development-burstpath" burstpath
```

For non-vowels, align the complete phone sequences before selecting
centres and extend the cutoff search through 124. On 424 development
centres in family C the fixed-filter screen selected [120,18,32]
(cutoff, resonance, balance). In burstpath set parallel_bp12 to [120,18]
in bank.json and balance_family to "C" and balance_depth to 32 in
phrase-model.json. Generate the performance from text again. CC53
follows the nearest predicted phone within 30 ms on either side with
a three-tap smoothing kernel. No reference timing enters the compiler.

Using the normalized WAVs at unchanged matchburst alignments, the
median centre distance fell from 5.676 to 5.521 dB. 252 improved and
172 worsened. Across 843 consonants the mean absolute burst contrast
error fell from 2.427 to 2.411 dB. With fresh alignments across 936
words the median distance fell from 6.28 to 6.27 dB but the mean rose
from 6.583 to 6.587 dB. Impulse flags increased from 43 to 57.
Keep this route experimental. No reserved comparison for burstpath.

All 2,782 attacks selected the intended sample. The 4,956 CC53 edits
brought the total to 100,616 channel messages. Serial simulation found
no extra queueing or early releases. Neither the filter response nor
the controller smoothing has been qualified on firmware.

### Separating filter response from serial timing

For each candidate start from matchburst, keep the PCM unchanged and
set parallel_bp12 in bank.json. Set balance_family to "C" and the
listed balance_depth in phrase-model.json. Enable protect_transients
only for softpath and defer_balance only for slotpath. Generate all
32 development passages again from text.

```sh
for name in burstpath softpath slotpath
do
    python3 sounds/speech/measure_filter_impulses.py "$work/$name" \
        "$work/v1-development-matchburst" "$work/v1-development-$name"
    python3 sounds/speech/measure_filter_transfer.py "$work/matchburst" \
        "$work/v1-development-matchburst" matchburst --family C \
        --compare "$work/v1-development-$name" "$name"
done
```

The impulse comparison checks both saved renders against their MIDI
replays. Cross the original and rescheduled note, wheel and breath
times with dry and filtered playback. Use the same dry alignments for
level matching throughout. Count peaks within 2 ms as corresponding.
The four counts below are in order of original dry, original filtered,
rescheduled dry and rescheduled filtered.

| Variant | BP12 | Depth | CC53 edits | Other messages moved | Flags | Centre median (dB) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| burstpath | 120,18 | 32 | 4956 | 1793 | 43 / 57 / 43 / 57 | 5.521 |
| softpath | 116,0 | 32 | 5256 | 1950 | 43 / 44 / 44 / 46 | 5.569 |
| slotpath | 116,0 | 16 | 4956 | 0 | 43 / 43 / 43 / 43 | 5.552 |

In burstpath 20 new peaks appeared and six disappeared. Only five new
peaks fell in the 5 ms CC ramps. Softpath uses the compiler's existing
dry CC2 preview to exclude treble transients with more than 18 dB
crest factor over 30 ms. The envelope becomes busier around these
exclusions. Two of its six new peaks also occur with just the changed
timing. Slotpath schedules the base performance first and uses remaining
serial slots for absolute balance levels. Superseded levels may be
skipped if the wire is busy. Preserve the final reset to dry.

Slotpath preserves the ticks and payloads of all 95,660 base messages.
Serial simulation found no waiting or early releases. All 2,782 keys
were correct. One flag at 06-0024, 11.21642 s disappeared and one at
06-0064, 7.49517 s appeared. On listening to 06-0064 the gap before
"do" was much more conspicuous than the filter change. The aligned
gap was 310 ms against zero in the book. The preceding "my dear" had
pitch errors of 397 and 422 cents. The filter cannot fix this phrasing.

Select slotpath for reserved evaluation. Of 424 centres, 262 improved
and 162 worsened relative to matchburst. The mean absolute burst
contrast error on 843 consonants fell from 2.427 to 2.398 dB. Median
distance across 936 words fell from 6.28 to 6.27 dB while mean distance
remained 6.583 dB. The render still uses the approximate BP12 model.

On the twelve reserved passages the 1,488 added CC53 messages left
all 30,291 earlier messages at their exact MIDI ticks. All 853 keys
were correct and all twelve WAVs replayed byte for byte. There were
no queued messages or premature releases in serial simulation. The
stream check reproduced 3,734 messages with 63.5 ms minimum lead
after 2.12 s startup. Storage was 29,997,428 bytes.

The 314 words measured 6.05 dB, 101.87 cents and 30 ms. Pitch coverage
was 1,879 of 2,224 frames. Two new gaps and eight extensions exceeded
35 ms and five long pauses were missed. Median absolute onset error
was 250 ms. On 259 consonants mean absolute contrast error fell from
2.690 to 2.651 dB. Median onset level error rose from 3.65 to 3.88 dB.
Flags increased from 11 to 12, with a new candidate in 22-0056 at
0.53692 s. No clear isolated click was evident on listening there.
The opening clause was noticeably rushed. The filter experiment does
not resolve the differences in phrasing or qualify the voice for
transfer to firmware.

### Predicting register changes across punctuation

The training recordings contain 31 short comma-delimited phrases in
Frankenstein with "dear" among their first two words. The median pause
was 360 ms and the interquartile range was 180–465 ms. Removing every
pause after an address based on 06-0064 would ignore that variability.

Use the overtone inventory matrix from the recurrent clause experiment.
Recover clause texts in collection order and check track, clause size
and word lengths. Use only Frankenstein inventory tracks to estimate
word register residuals. Centre each track at its median. Regress on
punctuation on both sides of the current clause, lexical indicators,
clause size and interactions with the opening and closing two words.
Streaming keeps the preceding punctuation for both pitch predictors.
No future clause or recorded input is needed for this correction.

```sh
python3 sounds/speech/phrase_register.py "$work/four-books" "$work/overtone" \
    "$work/clause-words.npz" "$work/phrase-register.json"
python3 sounds/speech/phrase_register.py "$work/four-books" "$work/overtone" \
    "$work/clause-words.npz" "$work/phrase-projected.json" --preserve
```

Use slotpath as the base for all three variants. Set phrase_register
in phrase-model.json to the first output for intoned and the second
for registerarc. For registerfocus add minimum_cents of 50 inside
the second output. Playback footprints are 29,997,774, 29,997,809
and 29,997,828 bytes respectively.

Five folds grouped by chapter test the new correction only. Earlier
predictors have seen the inventory. Across 30,086 voiced words the
mean absolute centred planning error fell from 125.04 to 123.22 cents.
For 2,655 predicted changes of at least 50 cents it fell from 142.78
to 134.31 cents. The fitted correction also attenuated existing pitch
variation with a slope of -0.079736. Removing its linear projection on
the original planned pitch gave 124.72 cents overall and 143.82 against
150.85 cents on a different set of 1,363 changes of at least 50 cents.
Refitting the projected model reproduced its JSON byte for byte.

```sh
for name in intoned registerarc registerfocus
do
    python3 sounds/speech/measure_phrase_register.py "$work/slotpath" \
        "$work/v1-development-slotpath" "$work/v1-development-$name"
done
```

A reset is the change from the last shared voiced word of one clause to
the first shared voiced word of the next, within two words of the edge
on each side. Compare on the same voiced words within each pair.
Across 83 development boundaries the mean absolute reset error for
intoned fell from 193.04 to 185.89 cents, but the median rose from
154.46 to 156.05 cents. Generated word pitch spread fell from 178.62
to 167.58 cents. Registerarc restored the spread to 177.63 cents and
reduced mean reset error from 191.88 to 189.94 cents. Both variants
increased median voiced frame error from 126.73 to 128.30 cents.

Registerfocus changed MIDI in 13 of the 32 development passages.
The mean reset error fell from 191.06 to 183.06 cents and the median
from 153.32 to 134.44 cents across 83 shared boundaries. Median frame
error reached 126.42 cents. Median word spectral distance increased
from 6.27 to 6.29 dB. Impulse flags rose from 43 to 45. The "my dear
Victor" reading in 06-0064 remained too low. All three variants played
the intended 2,782 keys with no additional serial waiting in simulation.

Select registerfocus for the reserved comparison based on its improved
reset errors and preserved pitch spread. Reuse the same frozen text
selection and generate the listening index after scoring.

```sh
python3 sounds/speech/measure_phrase_register.py "$work/slotpath" \
    "$work/v1-evaluation/slotpath" "$work/v1-evaluation/registerfocus"
python3 sounds/speech/listening_report.py "$work/v1-evaluation/registerfocus"
```

Six of twelve MIDI performances changed. Over 27 shared boundaries,
median absolute reset error fell from 159.31 to 144.75 cents and mean
error from 184.27 to 180.37 cents. Median frame error fell from 101.87
to 98.95 cents with coverage of 1,884 of 2,224 frames. Word melody
correlation rose from 0.6836 to 0.6901. Across 314 words median
spectral distance rose from 6.05 to 6.06 dB and duration error remained
30 ms. Median absolute word onset error was 240 ms. Two new gaps and
eight extensions exceeded 35 ms. Five long pauses were missed. Eleven
impulses were flagged. On listening, "I know, I feel" in 13-0039 still
missed the emphasis. The aligned "feel" was 260 ms against 630 ms.

All 853 keys were correct. The twelve WAVs replayed identically from
MIDI. Serial simulation found no queueing or early releases in 31,796
messages. The long-first stream reproduced 3,734 messages with minimum
lead of 105 ms after 2.12 s startup in one run. Audiobook listening
quality remains unmet. No firmware transfer yet.

### Separating held vowels from the surrounding consonants

Use the final text targets after the duration network, before the
source-length allowance. The default stress report still uses the
earlier planning stage. This diagnostic requires the local UK G2P
model and stress dictionary.

```sh
python3 sounds/speech/measure_stress.py "$work/v1-development-registerfocus" \
    "$work/registerfocus" registerfocus "$work/registerfocus/stress.dict" \
    --g2p english_uk_mfa --final
```

For 124 primary vowels overlapping a held note the means were 127.26 ms
recorded, 120.24 ms planned and 142.74 ms rendered. For 168 without a
hold the means were 88.69, 84.91 and 81.49 ms. The 92 single vowels with
an overlapping hold averaged 172.61, 160.41 and 221.20 ms. Extending
every held note would make the existing average excess larger.

Start each variant from registerfocus. Set single_gate_weight to 1 for
singlegate. For middlegate use 0.5 and set keep_final_gate to true.
For wordgate use 1 and add gate_margin_ms of 12. The local gate limits
the hold to the estimated missing vowel duration plus 12 ms and allows
a minimum 28 ms for entry and release. Wordgate applies the requested
reduction only to the extent that the selected source word still
exceeds the unpadded text duration by 12 ms. It estimates boundaries
before wheel changes and recomputes pitch and energy gestures on the
trimmed sequence. The adjustment remains entirely in MIDI compilation.

```sh
python3 sounds/speech/measure_single_gate.py "$work/registerfocus" registerfocus \
    "$work/v1-development-registerfocus" "$work/v1-development-singlegate" \
    "$work/v1-development-middlegate" "$work/v1-development-wordgate"
```

For paired measurement use the midpoint of the baseline note gate to
identify single vowels. Require identical ordered phone labels for the
recording and all renders. This stricter phone matching and different
gate rule give 90 of 94 eligible development words. Use --position final
or --position interior for a breakdown by clause position.

| Variant | Mean signed vowel error (ms) | Mean absolute vowel error (ms) | Mean absolute word error (ms) | All 936 words median dB | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| registerfocus | +47.67 | 59.89 | 58.11 | 6.29 | 45 |
| singlegate | +7.56 | 38.89 | 57.67 | 6.23 | 49 |
| middlegate | +32.00 | 49.56 | 55.56 | 6.28 | 49 |
| wordgate | +27.33 | 46.44 | 48.44 | 6.26 | 50 |

All variants selected the same 2,782 samples in order. The full reduction
increased mean absolute word error on 24 clause endings from 37.08 to
50.42 ms. In 06-0033 the recording of "strong" spent 310 ms before the
vowel, 190 ms on the vowel and 120 ms after it. Registerfocus used
240, 240 and 90 ms. Shortening the vowel alone cannot restore the
syllable rhythm. Select wordgate for the reserved test on its lower
paired word error and improvement from 43.56 to 42.62 ms mean absolute
duration error across all development words.

```sh
python3 sounds/speech/measure_single_gate.py "$work/registerfocus" python \
    "$work/v1-evaluation/registerfocus" "$work/v1-evaluation/wordgate"
python3 sounds/speech/listening_report.py "$work/v1-evaluation/wordgate"
```

On 30 of 31 reserved held words, mean absolute vowel error fell from
59.67 to 56.67 ms but word error rose from 57.33 to 62.67 ms. Baseline
onsets and codas were short by 27.67 and 24.00 ms on average. Across
314 words the median spectral distance rose from 6.06 to 6.11 dB.
Median frame error remained 98.95 cents with 1,873 of 2,224 frames
covered. Median absolute word error stayed at 30 ms. Two new gaps and
eight extensions exceeded 35 ms. Five long pauses were missed. Flags
rose from 11 to 14. The three added candidates were in 13-0030 at
6.183 s, 22-0016 at 3.163 s and 22-0056 at 7.309 s. Listening did not
establish three separate clicks. Keep registerfocus as the baseline.

The trial used 29,997,871 bytes. All 853 note attacks selected the
intended sample, and all twelve SMFs reproduced their WAVs byte for
byte. Serial simulation reported no extra queueing or early releases
across 31,660 messages. The long-first stream test reproduced 3,680
messages with 59 ms minimum lead after 2.56 s startup in one run.

### Consonant duration inside existing sample pages

Among the 90 matched held monosyllables in the development analysis,
the recorded-versus-generated shortfall summed to 1,030 ms in the
stop and other consonant group, 960 ms for sonorants and 950 ms for
fricatives. Test three ways of extending consonants using space left
over in the final PCM page. Each operates close to a labelled phone
centre. Preserve outer fades, looped units, inhalations, MIDI addresses,
source provenance and storage rate. Update internal anchors and the
end position. No recording from the development or reserved chapters
is used in this operation.

```sh
python3 sounds/speech/consonant_span.py "$work/registerfocus" "$work/nasalspan" --mode voiced
python3 sounds/speech/consonant_span.py "$work/registerfocus" "$work/quietspan" --mode closure
python3 sounds/speech/consonant_span.py "$work/registerfocus" "$work/noisespan" --mode noise
python3 sounds/speech/consonant_span.py "$work/noisespan" "$work/roughspan" --mode closure
python3 sounds/speech/consonant_span.py "$work/roughspan" "$work/allspan" --mode voiced
```

Voiced mode adds one or two matched cycles to a sonorant. Require
agreement within 0.2 cycles of the stored pitch. Noise mode uses the
spectrum of a stable unvoiced fricative with deterministic randomized
phase. Blend with 5 ms equal-power fades. Closure mode expands a quiet
10 ms window with a cubic time map that preserves the slope at its ends.
Reject windows with RMS above 300 or peaks above 900 in signed 16-bit
PCM. Combined processing gives priority to fricatives, then closures,
then sonorants. Allspan extends 870 distinct regions by a median 4.86 ms,
4.707 seconds in total across the bank. The allocation stays at
28,191,504 sample page bytes. Reapplying each transform to its source
reproduced the stored samples and unit descriptions exactly.

For spangate use allspan with single_gate_weight of 1 and gate_margin_ms
of 12 in its phrase model. Generate fresh MIDI from each development text.

```sh
python3 sounds/speech/measure_consonant_span.py "$work/v1-development-registerfocus" \
    "$work/v1-development-allspan" "$work/v1-development-spangate"
python3 sounds/speech/measure_single_gate.py "$work/registerfocus" registerfocus \
    "$work/v1-development-registerfocus" "$work/v1-development-allspan" \
    "$work/v1-development-spangate"
```

| Variant | Matched word duration ratio | Mean absolute word error (ms) | Median dB | Voiced cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 0.9825 | 43.56 | 6.29 | 126.42 | 4 / 29 | 45 |
| nasalspan | 0.9840 | 43.25 | 6.28 | 125.20 | 5 / 32 | 48 |
| noisespan | 0.9870 | 42.93 | 6.31 | 122.83 | 5 / 31 | 48 |
| quietspan | 0.9868 | 43.07 | 6.32 | 125.20 | 5 / 30 | 52 |
| allspan | 0.9913 | 43.19 | 6.29 | 124.60 | 5 / 32 | 48 |
| spangate | 0.9855 | 42.55 | 6.27 | 124.60 | 5 / 32 | 49 |

With identical phone sequences across the baseline and both combined
variants, spangate reduced the mean signed shortfall of 491 fricatives
from 5.42 to 2.38 ms. Mean absolute error rose from 20.37 to 20.43 ms.
For 809 stop and other consonants the shortfall fell from 5.18 to
3.68 ms. For 677 sonorants it fell from 4.71 to 4.33 ms. On the 90
held words mean absolute vowel error fell from 59.89 to 45.89 ms and
whole-word error fell from 58.11 to 49.78 ms. Select spangate for
reserved comparison based on these timing gains and lower median
spectral and pitch errors. All five development variants passed key
selection and serial scheduling checks.

On the twelve reserved passages, 253 shared stop and other consonants
had a mean absolute timing error of 19.84 ms against 21.19 ms previously.
The 161 shared fricatives improved from 21.99 to 21.24 ms. Error on
209 sonorants rose from 22.25 to 22.49 ms. On 30 matched held words,
vowel error fell from 59.67 to 55.33 ms but whole-word error increased
from 57.33 to 60.00 ms. Across all 314 words the mean absolute duration
error went from 50.64 to 50.51 ms. Median duration error remained 30 ms.
Total word duration shortfall fell from 5.88 to 5.58 s.

Median spectral distance remained 6.06 dB. Voiced pitch error rose from
98.95 to 101.27 cents, with 1,855 of 2,224 frames covered. New gaps
over 35 ms rose from two to three, extensions from eight to ten, and
impulse flags from eleven to fourteen. Five long pauses were missed.
The additional aligned gap was 50 ms before "the" in 13-0030. On
listening, the rushed delivery of "eternal woe and tears" was more
prominent than the difference between variants. Keep registerfocus
as the baseline. These consonant edits alone do not resolve timing.

All 850 intended keys were selected. The twelve SMFs replayed byte
identically with no added waiting or early releases in serial simulation
over 31,801 messages. Long-first streaming reproduced 3,657 messages
with 98 ms minimum lead after 2.10 s startup. Playback footprint was
29,997,885 bytes. All qualification here uses the Python MIDI player.

### Competing internal breath locations and uninterrupted reading

Train a single softmax on inventory clauses with four or more words.
Include a zero-score alternative for continuous speech. The other rows
combine lexical context and dependency structure with estimated reading
time. Assign the longest internal gap of at least 120 ms as the target,
leaving two words on each side. Use five folds grouped by track. The
dependency parser and weights are compiler inputs only.

```sh
python3 sounds/speech/breath_choice.py "$work/four-books" \
    "$work/tooling/grammar/english.udpipe" "$work/breath-choice.json"
python3 sounds/speech/measure_breath_choice.py "$work/choicepace" \
    "$work/v1-development-registerfocus" "$work/v1-development-choicepace" \
    "$work/v1-development-choicewide" "$work/v1-development-choicegate"
```

| Predicted risk | Clauses | With long gap | Long gap at best position | Mean long gap total (ms) |
| --- | ---: | ---: | ---: | ---: |
| below 0.1 | 5980 | 116 | 71 | 6.5 |
| 0.1 to below 0.2 | 474 | 60 | 39 | 45.2 |
| 0.2 to below 0.4 | 348 | 105 | 70 | 107.0 |
| 0.4 to below 0.6 | 164 | 76 | 57 | 198.5 |
| 0.6 or more | 148 | 110 | 69 | 324.8 |

Use the output as the breath_choice field of registerfocus's
phrase-model.json and supply english.udpipe beside it. Budget 400 ms
times the probability of a break. Scale the word durations before unit
selection with a maximum increase of 16 percent. Choicepace distributes
75 percent of the budget around candidate boundaries with exponential
decay over 1.25 words. Choicewide sets focus to zero for uniform scaling.
Choicegate uses focus zero and threshold 0.4. None inserts silence.
Measure each clause from the first word onset to the last word end,
including gaps. Compute risk from the input text alone.

| Chapter 6 | Clause MAE (ms) | High risk MAE (ms) | Word MAE (ms) | Median dB | Median cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 189.0 | 684.3 | 43.56 | 6.29 | 126.42 | 4 / 29 | 45 |
| choicepace | 182.6 | 587.1 | 44.31 | 6.30 | 124.60 | 4 / 29 | 54 |
| choicewide | 179.7 | 562.9 | 44.19 | 6.32 | 125.20 | 5 / 31 | 48 |
| choicegate | 180.6 | 562.9 | 43.79 | 6.34 | 126.42 | 4 / 29 | 49 |

The seven clauses with risk at least 0.4 account for 4.79 s of the
10.30 s deficit across 105 clauses. Uniform scaling recovered 850 ms
there. All variants still missed 17 long gaps and had median absolute
onset error of 200 ms across 936 words. In 06-0083, both registerfocus
and choicewide join "points" directly to "served" where the original
has an audible breath. All intended sample keys matched and serial
simulation reported no waiting or early releases. The increased impulse
counts are screening flags, not confirmed clicks. Keep registerfocus.
No candidate advanced to reserved testing or hardware qualification.

### Predicting vowel colour from the synthesized spectrum

```sh
python3 sounds/speech/measure_vowel_colour.py "$work/v1-development-registerfocus" registerfocus
python3 sounds/speech/vowel_shelf.py "$work/registerfocus" "$work/shelfhalf" --depth .24
python3 sounds/speech/vowel_shelf.py "$work/registerfocus" "$work/shelf235"
```

Match vowel centres at least 60 ms long in chapter 6. Predict the 28
level-normalized reference bands with ridge regression on the generated
spectrum and vowel identity. Omit the whole passage being predicted.
Search 18 cutoffs, three resonance settings and four parallel levels
plus bypass. Estimate stationary transfer on the input power spectrum.
Use the current render including consonant routing as the input. This
screen uses alignments and does not generate a performance. Its oracle
uses the actual reference only to estimate headroom.

| 655 centres | Median dB | Mean dB | Better / worse |
| --- | ---: | ---: | ---: |
| Existing render | 5.612 | 5.934 | 0 / 0 |
| Best fixed setting on the same passages | 5.617 | 5.921 | 356 / 299 |
| Paired oracle | 5.000 | 5.221 | 655 / 0 |
| Ridge 10, halfway to prediction | 5.545 | 5.821 | 461 / 194 |
| Ridge 10, full prediction | 5.612 | 5.801 | 414 / 241 |

The first two bands near 160 and 236 Hz were high by 5.0 and 2.6 dB
on average. Test attenuation directly in the sample bank to avoid
controller traffic. Subtract 24 or 48 percent of a zero-phase third
order Butterworth low-pass at 235 Hz. Preserve loops, inhalations,
the first and last eight active samples and any unit that would fall
below the minimum peak. Fade the correction over 4 ms. Regenerate MIDI
from text and align independently. The full word metric starts its
mel filter edges at 170 Hz and is less sensitive to the lowest band.

```sh
python3 sounds/speech/vowel_shelf.py "$work/registerfocus" "$work/shelfvoice" --voiced --depth .36
python3 sounds/speech/measure_colour.py \
    --entry "$work/v1-development-registerfocus" registerfocus \
    --replay "$work/shelfhalf" --replay "$work/shelf235"
python3 sounds/speech/measure_colour.py \
    --entry "$work/v1-development-registerfocus" registerfocus --replay "$work/shelfvoice"
```

Shelfvoice uses raised cosine interpolation between phone centres,
subtracting 18 percent on vowels, 36 percent on sonorants and zero
at other centres. The stored sample rate determines the anchor clock.
Both fixed-MIDI comparisons use the same original and generated grids.
The intersection of eligible centres changes with the compared banks,
so use the corresponding baseline for each group.

| Mean absolute band shape error (dB) | Vowels | Sonorants | Fricatives | Other consonants |
| --- | ---: | ---: | ---: | ---: |
| registerfocus, global comparison | 4.263 | 4.705 | 4.755 | 6.547 |
| shelfhalf | 4.214 | 4.551 | 4.783 | 6.551 |
| shelf235 | 4.223 | 4.539 | 4.861 | 6.593 |
| registerfocus, voiced comparison | 4.263 | 4.705 | 4.755 | 6.590 |
| shelfvoice | 4.220 | 4.523 | 4.755 | 6.590 |

The voiced comparison covers 1,069 vowels, 596 sonorants, 491 fricatives
and 521 other consonants. The median 90 to 300 Hz excess on sonorants
fell from 1.56 to 0.95 dB. The shelf cannot correct missing pauses.
In 06-0002 the strong global correction thinned the voice while the
abrupt transition around "integrity" remained audible.

| Regenerated chapter 6 | Word median dB | Median cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: |
| registerfocus | 6.29 | 126.42 | 4 / 29 | 45 |
| shelfhalf | 6.28 | 124.60 | 4 / 29 | 55 |
| shelf235 | 6.33 | 126.42 | 5 / 30 | 72 |
| shelfvoice | 6.32 | 125.20 | 4 / 29 | 54 |

All three banks occupied 29,997,828 bytes each, selected all 2,781
expected keys and showed zero extra serial waiting or early releases.
Each missed 17 long gaps and had a median duration error of 30 ms.
The flags are transient candidates, not verified clicks. In 06-0064
the harsh transition from "looked" to "carelessly" is audible with both
registerfocus and shelfvoice. Retain registerfocus. None of the three
variants warranted a reserved or firmware run.

### Controlling repeated stop releases at unrelated joins

Use registerfocus with stop_join set to "split", "both" or "slots"
in phrase-model.json. Inspect the compiler's dry preview after CC2,
using 5 ms first-difference energy bins around each unrelated p, t
or k splice. Ignore low-level and strongly asymmetric pairs. Where
two peaks are separated by a trough of at least 10 dB, lower the
earlier burst by 9 dB up to the trough. Both and slots also reduce
loud merged peaks by up to 6 dB. Scale the existing CC2 contour and
restore the current expression value at the end. Use only bank and
MIDI playback. No reference audio enters the decision.

In 06-0064 the end of the t-k unit and beginning of the aspirated
k-vowel unit both contain a release. In stopslots, CC2 drops from 80
to 28 at 814 ms and returns to 80 at 854 ms. Relative to the 90th
percentile of 10 ms first-difference levels in the first two seconds,
the 820 ms bin dropped from -8 to -17 dB. The later release at 870 ms
remained at -5 dB. The original also has distinct t and k releases.
The whole sentence still sounds synthetic despite the softer attack.

```sh
python3 sounds/speech/measure_bursts.py \
    --entry "$work/v1-development-registerfocus" registerfocus \
    --entry "$work/v1-development-stopsplit" stopsplit \
    --entry "$work/v1-development-stopboth" stopboth \
    --entry "$work/v1-development-stopslots" stopslots
```

| Chapter 6 | Added CC2 | Changed non-CC2 events | Burst contrast MAE (dB) | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 0 | 0 | 2.384 | 4 / 29 | 45 |
| stopsplit | 63 | 112 | 2.379 | 5 / 30 | 46 |
| stopboth | 77 | 117 | 2.382 | 5 / 30 | 46 |
| stopslots | 76 | 0 | 2.383 | 5 / 31 | 45 |

Compare the absolute ticks and payloads of all 80,831 messages outside
CC2. Slots fits extra CC2 edges around the scheduled performance and
updates existing CC2 values in place. Each variant hit all 2,782 sample
addresses with zero extra serial waiting and no early releases. With
844 matched consonants, the burst contrast change was negligible.
Stopslots retained the word medians of 6.29 dB, 126.42 cents and 30 ms,
but incurred an extra aligned gap. Keep registerfocus and leave the
stop join modes experimental.

### Modulation of the stored recording and generated words

```sh
python3 sounds/speech/modulation_bank.py "$work/registerfocus" "$work/airmotion" --upper .35
python3 sounds/speech/modulation_bank.py "$work/registerfocus" "$work/bassmotion" --lower .35
for name in registerfocus airmotion bassmotion
do
    python3 sounds/speech/measure_modulation.py --takes "$work/four-books" "$work/$name"
done
python3 sounds/speech/measure_modulation.py \
    --run "$work/v1-development-registerfocus" \
    --run "$work/v1-development-airmotion" --run "$work/v1-development-bassmotion"
```

Measure RMS modulation in the log power of 90–900, 900–3000 and
3000–8000 Hz bands. Use 50 consecutive bins of about 2 ms at the centre
of each segment lasting at least 140 ms. Subtract the Hann-weighted
mean, apply the window and sum one-sided power over each modulation
range. Normalize by window energy. Compare 271 non-looping takes with
three or more phones and unchanged source duration against their exact
recording intervals. Separately compare 600 matched chapter 6 words
long enough in every variant. The latter include MIDI timing, sample
selection and the effects of independent alignment.

Airmotion boosts 12–52 Hz envelope motion above a 900 Hz crossover.
Bassmotion reduces 60–145 Hz modulation in the complementary low band.
Use a bounded gain curve and normalize each modified band for energy
before fading the correction out at the edges. Preserve looped notes,
inhalations and units shorter than 60 ms. Recompile MIDI after building
each bank. Airmotion changed 2,573 samples and bassmotion changed 2,578.

| Median modulation RMS (dB) | Source | Baseline | Airmotion | Bassmotion |
| --- | ---: | ---: | ---: | ---: |
| Takes, upper band 30–60 Hz | 1.62 | 1.30 | 1.47 | 1.30 |
| Words, upper band 30–60 Hz | 1.27 | 0.96 | 1.12 | 0.97 |
| Takes, low band 100–150 Hz | 0.86 | 0.88 | 0.88 | 0.82 |
| Words, low band 100–150 Hz | 0.60 | 0.76 | 0.74 | 0.72 |

The median absolute paired error on upper-band 30–60 Hz word motion
fell only from 0.55 to 0.54 dB with airmotion. On low-band 100–150 Hz
word motion it rose from 0.31 to 0.32 dB with bassmotion. The improved
population medians overstate the benefit on individual words.

| 936 words | Median dB | Median cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: |
| registerfocus | 6.29 | 126.42 | 4 / 29 | 45 |
| airmotion | 6.31 | 126.95 | 5 / 32 | 45 |
| bassmotion | 6.29 | 124.60 | 5 / 33 | 39 |

Both banks occupied 29,997,828 bytes, selected all 2,782 intended keys
and passed the serial scheduling check. Both missed 17 long gaps. In
06-0006 the vowels of "man" and "name" retained a mechanical quality.
Both involve separate looped nuclei exempt from these edits.

### Optimizing the sustain loop against recorded motion

```sh
python3 sounds/speech/loop_motion.py "$work/four-books" "$work/registerfocus" "$work/loopmotion"
python3 sounds/speech/loop_motion.py "$work/four-books" "$work/bassmotion" "$work/loopbass"
python3 sounds/speech/cycle_residual.py \
    --entry "$work/v1-development-registerfocus" registerfocus --bank "$work/registerfocus" \
    --entry "$work/v1-development-loopmotion" loopmotion --bank "$work/loopmotion"
```

For each nucleus compare the existing loop with legal pairs of rising
zero crossings. Preserve at least the existing attack length and reject
new pairs with normalized 6 ms boundary mismatch above 0.14. Use the
player's repeat operation to sample twenty overlapping 12 ms frames
starting at the wrap. Measure median absolute log power changes over
4, 8, 12 and 16 ms in five bands between 90 and 7000 Hz. Minimize mean
absolute error against the original inventory nucleus plus 0.15 times
median-band drift, four times boundary mismatch and a short-loop
penalty of half a hop divided by the repeat length. Only the two loop
coordinates change. All PCM and MIDI addresses remain fixed.

The objective improved for 115 of 125 loops. Median local loss fell
from 1.101 to 0.773 and median loop length grew from 488 to 1,072
frames. In 06-0006 the loops in "man" and "name" grew from 604 to
1,002 and 405 to 811 frames respectively. Both vowels still sounded
mechanical in the sentence. Across 63 shared centres near held joins
low-band cycle residual changed from -13.50 to -13.02 dB against
-21.89 dB recorded. Away from joins it moved from -21.44 to -21.08 dB
against -20.82 dB for 411 centres. The local objective does not cover
the transition between the held voice and the following sample.

| Chapter 6 | Median dB | Median cents | Word MAE (ms) | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 6.29 | 126.42 | 43.56 | 4 / 29 | 45 |
| loopmotion | 6.27 | 125.20 | 43.38 | 4 / 31 | 51 |
| loopbass | 6.31 | 124.60 | 43.10 | 5 / 32 | 43 |

Both loop variants fit in 29,997,783 bytes, addressed all 2,782 intended
samples and added no serial waiting or early releases. Median absolute
word duration error remained 30 ms. Keep registerfocus. No variant
advanced to the reserved passages or firmware qualification.

### Joint attack and release timing at held vowel exits

In a compact copy of registerfocus's phrase model set phase_release_ms
to 2.5. Use phase_release_choices of 1 for releasephase and 8 for
pairphase. For gateonly use 1 and set defer_release to true. Compile
chapter 6 again from text. The release search takes the best legal
attacks from the existing harmonic and period objective, then scores
nine gate offsets per attack using the loop waveform and the player's
release curve. Keep the original gate as a candidate. Exclude changes
crossing the onset or a subsequent use of the same MIDI key. Penalize
time displacement in both directions. Gateonly fits the proposed change
between already scheduled neighbouring messages after pitch feedback.

```sh
python3 sounds/speech/measure_release_phase.py \
    --entry "$work/registerfocus" "$work/v1-development-registerfocus" registerfocus \
    --entry "$work/releasephase" "$work/v1-development-releasephase" releasephase \
    --entry "$work/pairphase" "$work/v1-development-pairphase" pairphase \
    --entry "$work/gateonly" "$work/v1-development-gateonly" gateonly
```

Identify shared releases by passage, ordinal and both region files.
Measure the actual generated waveform at each MIDI Note Off plus
the 2.6 ms release lead. Use the same period estimator and three
frequency bands as cycle_residual.py. Of 293 shared releases, 278
were voiced in every version. More negative values indicate greater
periodicity. This diagnostic does not use the audiobook to time notes.

| Variant | Changed gates / following attacks | Voiced | Median cycle residual dB, low / mid / high |
| --- | ---: | ---: | ---: |
| registerfocus | 0 / 0 | 281 | -11.97 / -3.10 / -0.47 |
| releasephase | 273 / 231 | 283 | -12.22 / -3.10 / -0.48 |
| pairphase | 284 / 272 | 282 | -12.57 / -3.12 / -0.45 |
| gateonly | 182 / 0 | 281 | -11.99 / -3.07 / -0.38 |

Although releasephase holds the winning attack fixed locally, its
changes feed into pitch correction and scheduling. Compare complete SMFs
for gateonly. Of 100,584 channel events only 182 Note Off ticks changed,
with identical payloads. In 06-0006 both pairphase and gateonly retain
the mechanical quality of "man" and "name".

| Chapter 6 | Median dB | Median cents | Word MAE (ms) | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 6.29 | 126.42 | 43.56 | 4 / 29 | 45 |
| releasephase | 6.28 | 125.20 | 43.49 | 5 / 31 | 51 |
| pairphase | 6.29 | 126.42 | 43.68 | 4 / 29 | 51 |
| gateonly | 6.30 | 126.42 | 43.54 | 5 / 30 | 45 |

All three trials selected 2,782 intended keys with no serial waiting
or early one-shot releases. Median word duration error stayed at 30 ms
and 17 long pauses were missed. Keep registerfocus. Gate timing alone
gave little benefit, and the joint search increased impulse flags.
No trial advanced to the reserved passages.

### Replacing a planned hold with an intact syllable

```sh
python3 sounds/speech/held_takes.py "$work/four-books" "$work/registerfocus" \
    "$work/held-requests.json" --jobs 4
python3 sounds/speech/link_bank.py "$work/four-books" "$work/registerfocus" \
    "$work/held-requests.json" "$work/heldwide" --held --count 220 --normalize --link-weight 4
```

The survey runs the complete text planner through vowel lengthening
on known inventory text. It found 22,605 holds between pairs of
two-phone recordings across 3,939 texts and 3,089 distinct triphones.
Collect the sum of the three actual planned lengths for each request.
For sequences with at least ten observations, rank uninterrupted
recordings by the number of requests they could cover, with a triangular
weight falling to zero at 55 ms duration error. Require at least three
weighted matches. Within 80 percent of the best score use the existing
pitch, coverage, and level ranking. Only use sequences internal to one
word. Normalize with inventory phone and transition profiles. The local
build reused the previously checked inventory profile arrays.

Reserve these takes for the compiler after the ordinary hold decision.
Replace both flanks and the intervening loop as one operation only when
the total duration fits and neither phone boundary crosses a word edge.
The replacement still undergoes pitch, expression and MIDI scheduling.
The runtime uses the same single note protocol as every other one-shot.

For heldsyllable build 90 replacements and retain the default 40 ms
limit. For heldwide65 copy heldwide and set held_take_ms to 65 in the
compact phrase-model.json. The source inventory excludes all reserved
tracks. Recompile from text and align the resulting audio independently.

```sh
python3 sounds/speech/measure_held_takes.py "$work/heldwide65" \
    "$work/v1-development-heldwide65" "$work/v1-development-registerfocus"
python3 sounds/speech/measure_held_takes.py "$work/heldwide65" \
    "$work/v1-evaluation/heldwide65" "$work/v1-evaluation/registerfocus"
```

| Chapter 6 | Intact notes | Looped notes | Word median dB | Median cents | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| registerfocus | 0 | 293 | 6.29 | 126.42 | 4 / 29 | 45 |
| heldsyllable | 30 | 263 | 6.28 | 124.60 | 4 / 29 | 47 |
| heldwide65 | 49 | 249 | 6.30 | 124.60 | 5 / 31 | 41 |

Both trials selected every intended key across 2,741 attacks and
added no serial waiting or early releases. In 06-0006 "name" sounded
more continuous. On the 49 words containing the new heldwide65 notes,
median spectral error fell from 6.977 to 6.865 dB and median word
pitch error fell from 156.48 to 142.37 cents. Mean absolute duration
error rose from 60.82 to 65.51 ms. The banks also displace little-used
takes and can change other selections. Select heldwide65 for reserved
evaluation on the strength of the audible improvement, greater coverage
and fewer impulse flags. Keep registerfocus as the build input.

On the twelve reserved passages, ten distinct replacements played
twelve times. Among these twelve words the mean spectral distance
went from 6.502 to 6.209 dB and the mean absolute word pitch error
from 136.91 to 107.78 cents. Median word pitch error rose from 74.76
to 80.36 cents. Mean absolute duration error rose from 34.17 to 39.17 ms.
In 13-0019 "thought" sounded smoother and changed from 8.007 to 7.338 dB.
In 13-0011 "man" remained too high by 371 cents and 40 ms too long.

Across all 314 words the spectral and duration medians stayed at
6.06 dB and 30 ms. Voiced frame error rose from 98.95 to 100.24 cents,
with 1,880 of 2,224 frames covered (84.53 percent). There were two new
gaps and eight extended gaps over 35 ms, five missed long pauses and
nine impulse flags compared with eleven before. Median absolute onset
error increased from 240 to 250 ms. This remains a research candidate.

All 841 attacks addressed the expected keys. The 31,911 messages
added no serial waiting or premature releases. Each of the twelve MIDI
files replayed to byte-identical PCM. Playback storage was 29,994,891
bytes including metadata and alignment. Long-first streaming reproduced
3,732 messages after 2.37 s startup with just 16.46 ms minimum lead.
One timing run does not establish a worst-case latency guarantee.
The listening comparison still fails audiobook quality. No firmware
qualification or bank reduction yet.

### From text pitch to realized word register

```sh
python3 sounds/speech/measure_pitch_transfer.py "$work/heldwide65" \
    "$work/v1-development-heldwide65"
python3 sounds/speech/clause_net.py collect "$work/four-books" "$work/heldwide65" \
    "$work/heldwords.npz"
for size in -1 0 280
do
    python3 sounds/speech/reading_register.py "$work/four-books" "$work/heldwide65" \
        "$work/heldwords.npz" "$work/reading-$size.json" --size "$size"
done
```

Replan the text and observe word targets before phone gestures and
pitch bends. Compare with the word pitch medians from the rendered
audio. Use the same UK pronunciation environment as for generation.
In chapter 6 on 909 comparable words the mean register relative to
214 Hz was +43.7 cents recorded, -6.5 planned and -0.8 played.
Mean absolute error to the book was 146.2 cents for the plan and 150.1
for the render. The absolute plan-to-render difference averaged
56.9 cents. This includes intentional movement within words.

Collect 108,830 word records in 14,772 inventory clauses. Use only
30,086 Frankenstein words with valid vowel pitch residuals for the
new calibration. Compare five folds grouped by track. Validate the
added correction only, since the upstream models have used inventory
audio. The measurement uses inventory vowel centres, which differ
from the final assessment's word window medians. No chapter identifier
or reference pitch is supplied to the text compiler.

| Inventory estimate | Mean absolute planning residual (cents) |
| --- | ---: |
| Original | 138.39 |
| Constant median | 136.13 |
| Punctuation and clause length | 136.10 |
| Add 280 word features | 136.24 |
| Median tapered from -150 to +50 cents | 135.60 |
| Median tapered from -100 to +200 cents | 135.24 |

Use the model as reading_register inside heldwide65's compact phrase
model. Readbase uses size -1 and readmark size 0. The full inventory
median is 32 cents. Lowtaper and wideslope use readbase with a taper
array of [-150,50] and [-100,200] respectively. Scale the offset
linearly from full to zero between these limits on the predicted word
pitch relative to 214 Hz. No new MIDI controllers are required.

Across 903 jointly voiced words, the mean register increased from
-0.8 cents in heldwide65 to +26.6 with readbase and +27.6 with
readmark. Mean absolute word pitch error fell from 150.0 to 147.5
and 146.7 cents. The average absolute pitch reset error across 83
boundaries rose from 182.82 to 184.40 and 185.10 cents. In 06-0064
the audible break between "Victor" and "do" remained.

| Chapter 6 | Median dB | Median cents | Total word delta (s) | New / extended gaps | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| heldwide65 | 6.30 | 124.60 | -4.25 | 5 / 31 | 41 |
| readbase | 6.29 | 121.11 | -7.13 | 5 / 30 | 53 |
| readmark | 6.28 | 121.11 | -7.22 | 5 / 32 | 57 |
| lowtaper | 6.25 | 121.11 | -5.63 | 5 / 29 | 49 |
| wideslope | 6.24 | 122.83 | -6.20 | 5 / 30 | 44 |

Readbase and readmark selected 2,741 intended keys each. Both tapered
variants selected all 2,739 expected keys. None incurred serial waiting
or premature releases. Across 904 shared voiced words the mean absolute
word pitch error was 149.89 cents for heldwide65, 148.59 for lowtaper
and 147.89 for wideslope. Mean absolute register reset error went from
182.43 cents to 190.57 and 185.50 respectively. The higher playback
speed increased the total duration shortfall in all four trials. Select
wideslope for the reserved comparison based on the lowest median spectral
distance, smallest increase in impulse flags and lower mean word pitch
error among the two tapered variants.

Across the twelve reserved passages wideslope increased median word
spectral distance from 6.06 to 6.08 dB, median voiced frame error from
100.24 to 100.39 cents, and total word duration shortfall from 5.80 to
6.37 s. Duration error remained 30 ms. Voiced coverage was 1,876 of
2,224 frames (84.35 percent). Two new gaps, nine extensions, five missed
long pauses and eight impulse flags remained. The median absolute reset
error on 27 shared clause boundaries improved from 144.75 to 130.02
cents but word melody correlation fell from 0.695 to 0.678.

The signed word pitch difference (generated minus recorded) on 156
voiced words in chapter 13 rose from +43.49 to +59.17 cents. On 152
voiced words in chapter 22 it moved from -4.71 to +12.95 cents. These
are diagnostic strata only. Do not select a correction by chapter.
In 13-0030 "eternal woe and tears" still sounds rushed in both versions.

All 841 addresses matched. The 31,929 messages passed serial simulation
with zero waiting and no short one-shots. All twelve saved performances
reproduced the Python audio byte for byte. Long-first streaming replayed
3,725 messages with 57 ms minimum lead after 2.25 s startup. Playback
storage was 29,995,035 bytes. The development improvement did not
generalize. Keep heldwide65 and leave register calibration disabled.

### Timing audit of heldwide65

Run `measure_word_pace.py` with the selected bank and the development
or evaluation directory. Pass `heldwide65` for development and `python`
for evaluation. Signed mean differences in milliseconds per word are

| Set | Words | Plan minus book | Playback minus plan | Playback minus book |
| --- | ---: | ---: | ---: | ---: |
| Development | 936 | -5.31 | +0.77 | -4.54 |
| Development clause endings | 115 | +4.42 | -14.50 | -10.09 |
| Evaluation | 314 | -19.01 | +0.54 | -18.47 |
| Evaluation clause endings | 41 | -11.96 | -20.72 | -32.68 |

Playback follows the overall planned tempo on average. Local errors
cancel in that average. The median absolute playback deviation from the
plan is 18.93 ms in development and 22.64 ms in evaluation, rising to
34.15 and 40.02 ms at clause endings. Separate phrase tempo prediction
from clause ending articulation when testing timing changes. In development,
17 missed long pauses account for 4.74 s of the 6.53 s gap deficit.

### Whole periods after planning the wheel

In a copy of heldwide65 set `sustain_clock_ms` to 55. Integrate the
initial onset-guarded pitch wheel and compare each final word's elapsed
time with its text target. For an existing loop wholly inside the word,
add the nearest number of periods within the time limit before aligning
joins. Warp control points across the changed span. For beatloop also set
`sustain_interior` to true.

| Development | Gate changes over 8 ms | Total word drift (ms) | Mean absolute word error (ms) | Median dB | Median cents | Impulse flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| heldwide65 | 0 | -4250 | 43.66 | 6.30 | 124.60 | 41 |
| cadenceloop | 11 | -3970 | 43.94 | 6.30 | 124.60 | 41 |
| beatloop | 20 | -3770 | 43.79 | 6.30 | 125.20 | 44 |

All 2,741 sample addresses matched in each trial. Both missed 17 long
gaps and introduced five gaps over 35 ms. In 06-0011 the spoken name
“Reuss” still differs audibly from the recording. The absolute timing
error increased despite a smaller signed bias. Keep the option disabled.

### Competing pairs of internal breaths

Compare the single-break classifier with a joint distribution over no
break, one break, or two breaks. Leave two words on each side and at
least two words between breaks. Score pairs by the sum of both single
scores plus a learned penalty based on predicted spacing and the shortest
remaining group. Marginalize the distribution to rank individual boundaries.

Run with the dependency parser on PYTHONPATH and the cached inventory
parses and baseline weights from breath_choice.py.

```sh
python3 sounds/speech/breath_pairs.py "$work/four-books" \
    "$work/clause-parses.json" "$work/pairbreath.json" \
    --development "$work/v1-development-heldwide65" \
    "$work/tooling/grammar/english.udpipe" "$work/choice-trained.json"
```

Five folds grouped by inventory track cover 37,766 candidate boundaries
including 513 gaps of at least 120 ms. Average precision rose from 0.271
to 0.277. The best 100 positions contained 57 and 55 true gaps respectively.
In chapter 6 the two-word minimum leaves 596 candidates and 16 true gaps.
Average precision rose from 0.226 to 0.246. The best 20 included four and
six true gaps. Both models incorrectly preferred breaks before “where”
in 06-0006, “before” in 06-0080 and “than” in 06-0034. Do not insert
silent intervals from these rankings. No evaluation audio was used.

### Text pronunciation and alignment audit

The offline UK predictor gives two vowels in “Reuss” while live fallback
produces a single long /uː/. The chapter 6 recording sounds like “Royce”.
A compiler dictionary can now have a sibling `pronunciation-rules.json`.
The development experiment used
`{"aliases":{"reuss":"royce"},"derive":true}`.
Aliases fill missing entries only. The optional derivation uses a single
affix with a known stem. Live and batch modes both expand before calling
their fallback. Generated words cannot become stems for future inputs.
No extra playback controls or sample data are required. This name correction
was chosen by listening to development material.

On 32 development passages five MIDI files changed and all 2,740
sample addresses matched. Serial simulation reported no queue delay
or early release in 100,799 messages. Impulse flags increased from 41
to 44. The stock aligner assigned 50 ms to the whole of “disinclination”
in the trial, despite a clearly audible complete word. The unknown phone
label also displaced following word boundaries. Compare all recordings
with one common expanded pronunciation inventory before drawing conclusions.

```sh
python3 sounds/speech/realign_book.py "$work/heldwide65/pronunciation.dict" \
    "$work/tooling/models-frozen/pretrained_models" "$work/paired-audit" \
    "$work/v1-development-heldwide65" "$work/v1-development-wordroots" \
    --alias reuss royce
python3 sounds/speech/measure_word_forms.py "$work/heldwide65/pronunciation.dict"
```

The paired audit covered 96 files and had no unknown phones. Both
readings of “disinclination” were 10 ms short. Distance fell from 11.789
to 9.253 dB on “Reuss”, with a 90 ms excess duration in the new reading.
Across 936 words the median went from 6.29 to 6.28 dB. Both had 125.20
cents and 30 ms median error. In a separate deterministic dictionary
probe, sample up to 50 words per group with known stems and compare
each predicted sequence with all listed variants. The UK G2P model
may already have seen the target words. This is a consistency check.

| Group | Words | UK G2P matches | Derived matches |
| --- | ---: | ---: | ---: |
| Possessive | 16 | 14 | 10 |
| dis- | 50 | 49 | 35 |
| -ily | 38 | 36 | 24 |
| -ly | 50 | 49 | 28 |
| -s | 50 | 47 | 43 |
| un- | 50 | 50 | 26 |

Keep derivation disabled. Use explicit aliases for known name readings.
Do not count this edited development name as independent evidence.

### Independent remeasurement of the unchanged heldwide65 audio

The following command requires the MFA executable on PATH. It builds
a temporary shared dictionary from the texts, accepts multiple UK G2P
variants, realigns originals and renders together and rejects any remaining
unknown phones. It leaves the previous evaluation untouched. It does not
recompile MIDI or take timing or melody from the original for synthesis.

```sh
run="$work/v1-evaluation/heldwide65"
python3 sounds/speech/realign_book.py "$work/heldwide65/pronunciation.dict" \
    "$work/tooling/models-frozen/pretrained_models" "$run/alignment-audit" "$run"
python3 sounds/speech/listening_report.py "$run/alignment-audit"
```

Four missing spellings affected five occurrences across four passages.
In 22-0080 the previously reported 50 ms for “Clerval” became 630 ms,
consistent with listening. The signed error changed from -480 to +30 ms.
All 314 words were paired. The new medians are 6.05 dB, 97.56 cents and
30 ms, with 1,896 of 2,226 voiced frames comparable (85.18 percent).
There was one new gap over 35 ms, eight extensions and four missed
long pauses. Median absolute onset error remained 250 ms. These are
measurement changes only. Use common alignment for future paired trials.

### Matching common sample neighbors and measuring joins against the reader

Compile inventory text with the selected voice and count ordered endpoint
pairs after sustain insertion and complete-take substitution. Ignore all
reserved chapters. The 1,416 Frankenstein texts covered by the lexicon
gave 33,605 vowel transitions and 8,650 distinct pairs. Of 939 development
joins, 840 used a pair observed in the training plans.

```sh
python3 sounds/speech/splice_graph.py "$work/four-books" "$work/heldwide65" \
    "$work/splice-graph.json"
python3 sounds/speech/splice_colour.py "$work/heldwide65" "$work/splice-graph.json" \
    "$work/splicefit"
python3 sounds/speech/splice_pitch.py "$work/heldwide65" "$work/splice-graph.json" \
    "$work/splicetune"
```

Treat each usable sample endpoint as a graph vertex. Minimize squared
differences across edges weighted by the square root of occurrence count
plus squared corrections weighted by 0.6 times vertex degree plus 1.2.
Splicefit measures twelve spectral bands, removes the mean log level
and applies a symmetric FIR correction of up to 5 dB near each edge.
Splicetune instead measures pitch over three nearby windows, fixes loop
vertices and changes the local sample clock by at most 100 cents, returning
to the original clock inside the sample. Both leave loop PCM untouched,
preserve the outer crossings and use 29,994,891 playback bytes.

Render the same chapter 6 development labels from each bank and align
each trial alongside heldwide65 with realign_book.py, using the development
alias for Reuss. For the comparison below use the reference and heldwide65
grids from the paired splicefit run.

```sh
python3 sounds/speech/splice_reference.py "$work/paired-splices/grids" \
    --entry "$work/v1-development-heldwide65" "$work/heldwide65" \
    --entry "$work/v1-development-splicefit" "$work/splicefit" \
    --entry "$work/v1-development-splicetune" "$work/splicetune"
python3 sounds/speech/splice_reference.py "$work/paired-splices/grids" \
    --entry "$work/v1-development-heldwide65" "$work/heldwide65" --diagnose
```

Use identical adjacent sample files at the same note index. Map baseline
join position to the same fraction of the same vowel in the recording.
Require matching word index, spelling, vowel sequence and vowel ordinal
and at least 23 ms clearance on both sides of both aligned positions.
The five windows spaced 5 ms apart must be voiced for every signal.
The following medians cover 408 matched joins. Curvature is the mean
absolute second difference in cents. Steps are local maxima.

| Signal | Pitch step (cents) | Curvature | Level step (dB) | Mel step (dB) |
| --- | ---: | ---: | ---: | ---: |
| Recording | 9.44 | 2.50 | 0.430 | 1.599 |
| heldwide65 | 20.27 | 10.52 | 0.506 | 2.078 |
| splicefit | 20.72 | 10.53 | 0.513 | 1.984 |
| splicetune | 19.73 | 10.53 | 0.510 | 2.076 |

In the separate diagnostic, 419 joins met the conditions. Removing the
parallel filter left median pitch step at 20.27 cents. Removing bends
too, after recovering the source clock for MIDI events and measurement
positions, increased it to 25.83 cents. Keep breath control in both
diagnostics. Across 117 direct joins the full render reached 23.65 cents
against 9.74 in the recording. At 151 entries and 151 exits of sustained
vowels the corresponding readings were 17.87 versus 9.05 and 20.73
versus 9.84 cents. Large local pitch curvature remains even without
wheel modulation.

Splicefit changed 1,409 samples and splicetune 1,275. The two paired
936-word comparisons each gave 6.29 to 6.28 dB median and 6.54 to
6.55 dB mean. Both trials reached 124.60 cents and 30 ms median. Both
added one gap extension over 35 ms, with four new gaps as before.
The impulse screen rose from 41 flags to 52 and 48 respectively.
All 2,740 and 2,741 attacks selected the expected samples with no
serial waiting or early releases. In 06-0006 the edited vowel in “man”
and the rushed continuation after “Beaufort” remain audible. Retain
heldwide65 and leave both experimental changes out of the reserved test.
