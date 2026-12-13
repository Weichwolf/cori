# GPU host handoff

Work through [#2](https://github.com/Weichwolf/cori/issues/2) first.
The previous machine ran Python 3.13.5, NumPy 2.5.5 and SciPy 1.18.1.
Install an accelerator runtime appropriate to the new host and record the
GPU, driver, VRAM and a measured device calculation before claiming acceleration.
The existing numerical code is CPU-based.

## Corpus

See the [solo catalogue and expansion plan](corpus-expansion.md) for
the additional Cori projects and the reserved whole-book evaluation.

Use a separate environment for Montreal Forced Aligner 3.3.10. Put its
`mfa` executable and FFmpeg on PATH alongside curl. The alignment frontend
uses Vosk and the small English US 0.15 model to locate text in recordings.
Use the UK dictionary and acoustic alignment for phones. Keep all models local.

```sh
. .venv/bin/activate
python -m pip install -r requirements-corpus.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work="$PWD/local/cori-speech"
export MFA_ROOT_DIR="$work/tooling/models"
mkdir -p "$MFA_ROOT_DIR"
mfa model download acoustic english_mfa
mfa model download dictionary english_uk_mfa
mfa model download g2p english_uk_mfa
python tools/corpus.py fetch
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -o "$work/vosk.zip"
unzip -q "$work/vosk.zip" -d "$work"
python tools/corpus.py prepare --recognizer "$work/vosk-model-small-en-us-0.15" --jobs 2
python tools/verify_cuts.py
python tools/corpus.py audit
python tools/corpus.py merge
```

The fetcher downloads the four Archive.org editions and matching Gutenberg
texts and checks the MP3 sizes and MD5s. It reuses verified local files.
Inspect any source or alignment drift before merging. Never silently overwrite
the frozen protocols to make a new run pass. Run the source check before
training. It performs fresh FFmpeg decodes of the eight evaluation
chapters and compares the full 44.1 kHz tracks and 48 published 16 kHz
cuts byte for byte. It also verifies each transcript against its chapter. The historical merge contains
6,490 aligned inventory clips. One Black Beauty clip was unaligned.

| Book | Archive identifier | Gutenberg | Reserved track IDs |
| --- | --- | ---: | --- |
| Frankenstein (1818) | frankenstein_cs_librivox | 41445 | 6, 13, 22 |
| A Guide to Men | guidetomen_1002_librivox | 30630 | 103, 109 |
| The War of the Worlds v3 | waroftheworlds_ver3_1710_librivox | 36 | 203, 218 |
| Black Beauty v2 | blackbeauty_0910_librivox | 271 | 305, 337 |

Track 6 is development only. Chapters 13 and 22 supply the twelve locked
regression passages in protocol/frankenstein.json. They have already been
heard. Set aside additional untouched passages for future blind listening.

## Baseline and evaluation

Build the initial inventory under a fresh directory. This basic build is an
entry point for issue #3. It does not recreate the tuned 2,880-region reference
with one command. Never overwrite a fresh layout with the old bank.json.

```sh
src=sounds/speech
bank="$work/base"
python "$src/build_bank.py" "$work/four-books" "$work/four-books/textgrids" "$bank" --budget 30000000
python "$src/train_prosody.py" "$work/four-books" "$work/four-books/textgrids" "$bank/prosody.json"
cp "$MFA_ROOT_DIR/pretrained_models/dictionary/english_uk_mfa.dict" "$bank/pronunciation.dict"
python "$src/book_cases.py" "$work/alignment" "$work/full-textgrids" "$bank" "$work/dev" --development 12 --g2p english_uk_mfa
```

Use `tools/check_reference.py --bank` only for an exact phaseprotect
reconstruction. For an intentional new bank use book_cases.py to audit its
own budget and source tracks. The training-only prosody_probe.py diagnoses
how close the compiler can come when given measured word durations and median
vowel F0. It rejects reserved tracks and avoids intervals used by the bank.

After development, lock the candidate and generate the test MIDI before opening
the reference audio. The commands below use new output directories.

```sh
run="$work/evaluation"
python "$src/book_cases.py" "$work/alignment" "$work/full-textgrids" "$bank" "$run" --holdout protocol/frankenstein.json --g2p english_uk_mfa
python "$src/realign_book.py" "$bank/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$run/audit" "$run"
python "$src/listening_report.py" "$run/audit"
python "$src/measure_wire.py" "$bank" "$run"/*.mid
python "$src/check_stream.py" "$bank" "$work/stream-check" --long-first
```

Only text is input to test synthesis. Inspect original/Python A/B audio,
pitch coverage, long and new pauses, boundary impulse candidates and timing
drift. Speech recognition is excluded from acceptance. The stricter engineering
targets are 6 dB, 150 cents and 25 ms. Require natural transitions and
sentence rhythm even if medians pass. Only after listening acceptance,
qualify a single part in Desktop 1.25 and then reduce the bank below
15,000,000 bytes with at most 0.5 dB and 30 cents extra median error.

## Current evidence and next experiment

On 12 inventory passages with 249 words, supplying measured word targets
changed F0 error from 145.98 to 79.61 cents and timing from 40 to 30 ms,
while log-mel distance rose from 6.29 to 6.39 dB. Both readings still sounded
assembled. Full F0 curves, energy and pauses were not supplied. This is a
diagnostic of the current planner, not an upper bound for every synth.

The phaseprotect model searches Note On placements after DIN scheduling.
It protects sharp sample transients and optimizes neighboring attacks together.
All twelve reference SMFs replayed byte-identically, 841 attacks selected the
expected keys, and 31,911 messages simulated with zero queueing. The long
first-block test left only 7.8 ms of lead in one local run. This is insufficient
evidence for reliable real-time operation on another host.

For a sentence x, let m be discrete MIDI, B the shared bank, P the shared
patch and R the synth. Fit a streaming predictor of m from x and minimize
the distance of R(B,P,m) from training audio. Alternate MIDI fitting, bank
selection and patch search. Compare independent ablations. Include spectral
shape, pitch, timing, energy, pause decisions and phase continuity. Enforce
legal sample addressing, memory, CC quantization and DIN bandwidth throughout.
Require CPU replay on final candidates. Keep improvements only when supported
by listening and held-out development data.

## Rebuild on trixie (issue #2)

The source check on Debian 13.8 used Python 3.13.5, NumPy 2.5.5, SciPy
1.18.1 and FFmpeg 7.1.6. All 117 VBR MP3 files matched the Archive.org
sizes and MD5s. Their total reported duration was 79,940.7 seconds before
segmentation. FFmpeg decoded every audio stream with error checking enabled.
Some ID3 comments have invalid byte order marks. Keep the original files
unchanged so the checksums remain verifiable. The four Gutenberg texts
split into 29, 12, 27 and 49 sections in the table order above.

The GeForce RTX 3060 reported 12,510,101,504 bytes via CUDA with driver
620.70.10. A local cuBLAS 12.8.4.1 smoke test multiplied two 2048-square
FP32 matrices of ones with alpha 1 and beta 0. After one warmup, 100
operations took 218.196 ms measured on the host with device synchronization
at both ends. Every element of the last result equalled 2048. This measures
dense matrix multiplication only. The CUDA 12.8.93 compiler hit conflicting
glibc math declarations, so the test called cuBLAS directly from host C++.

Use Vosk 0.3.45 with small-en-us 0.15 and a separate conda-forge
environment with Python 3.12 and Montreal Forced Aligner 3.3.10.
The downloaded MFA releases were english_mfa acoustic 3.1.0,
english_uk_mfa dictionary 3.1.0 and english_uk_mfa G2P 3.0.0.
Run the audit before building any bank. It checks each clip's role and
transcript, resolves all twelve frozen passages per book, and reports
aligned inventory hours, skips and unknown phone intervals. Inspect
unknown phones separately before using any passages for evaluation.

See the [Guide development probe](guide-probe.md) for the paired-bank
comparison, streaming regression and listening notes.

### Split isolation and pronunciation probe

The fetcher now labels all nine excluded tracks before segmentation.
Preparation derives the same roles from the original track IDs even with
an older source catalogue. MFA single-speaker mode disables adaptation,
but the four-clip smoke test still produced one shared cepstral mean and
variance entry for all clips. Run separate MFA processes with separate
input trees and working directories for inventory, development and test.
The audit rejects misplaced TextGrids. To rebuild an older combined
alignment, retain the old directory separately and prepare the splits in a
fresh work directory. Never merge old and new grids.

All 48 frozen transcripts were found verbatim in the normalized Gutenberg
chapters. On inventory clips 01-0000 through 01-0003, the stock UK
dictionary produced four unknown intervals (remotest, terrors, spectres,
developes). Extending the dictionary with UK G2P using
`realign_book.extend` and rerunning alignment reduced this count to zero.
The generated /s p ɛ k t z/ for "spectres" omits the second vowel expected
from the dictionary's "specter" /s p ɛ k t ə/. Keep the stock alignment
as a baseline. Review predicted phones and boundaries before adopting
an expanded lexicon. No listening result follows from this probe.

### Recognition repeatability and the locked excerpts

On this host the original shared-worker pass produced 2,304 Frankenstein
inventory clips (22,903.370 s) before alignment. Its complete manifest
SHA-256 was `53a7a9c5f2be781189b399eda3079d1de0d026be2a834ecb9fd5340fac07927a`.
All twelve frozen excerpts matched in ID, chapter, role, text, offset
and duration. The anchor coverage for 22-0016 differed (0.88 versus
0.92). The historical inventory had 2,302 aligned clips and 22,911.660 s.
Do not use the new run as an exact reconstruction of the old bank.

Repeated recognition of Frankenstein track 4 within one process yielded
different segmentation records. Two fresh processes matched the first
pass exactly. The revised preparation runs one track per process and
uses a separate cache. For the eight evaluation chapters it cuts only
the published excerpts, checking their text against the corresponding
Gutenberg chapters. No recognition score determines their inclusion.
Keep all other passages in those chapters unavailable to fitting.
Track 6 remains development only.

In the four-clip pronunciation probe, listening to the original phrase
"a mere tale of spectres or enchantment" confirmed an audible short second
syllable in "spectres". A zero count of unknown phones alone would miss
the G2P error.

### CUDA smoke test

With PyTorch 2.11.0+cu128, run `python tools/check_accelerator.py`.
The test writes 64 Standard MIDI files, parses them through the reference
player and compares 64 independent one-second pitch-bent readings of a
shared seeded noise sample against CPU PCM. All 2,822,400 gated frames
matched exactly on the RTX 3060. One run measured 232.23 ms for the CPU
mix and 7.84 ms per batch for CUDA interpolation with inputs resident
(146.1 MiB peak allocated). These timings exclude MIDI parsing. The GPU
timing also excludes transfer and pitch-step preparation. This is a
single-note arithmetic check. Overlaps, mixed rates, loops, releases,
controller changes and filter state still need validation in issue #4.

### Inventory-only pitch-wheel search

Run `python tools/probe_wheel.py` after the isolated Guide segmentation.
The two- and four-worker runs produced byte-identical Guide output trees
including word caches, audio, labels and the 409-row manifest
(`3ec0fb53259bbdb61ea881227f6951a440e37056dba2eafa5e20fb171b2cb5f9`).
Of those rows, 397 are training clips. Their duration increased by 1.680 s
relative to the earlier inventory.

A separate alignment probe removed illustration labels, replaced brackets
and double hyphens with spaces, and used `realign_book.extend` on alphabetic
inventory words. Stock UK alignment had 330 unknown phone intervals across
397 training clips. The revised alignment had 14 across the same clips,
including numerals and bracketed text. Retain the stock baseline for the
full rebuild. The probe's boundaries for two readings of "matrimony" are
recorded in chapter frames in the wheel test.

The RTX 3060 searched 64 pitch trajectories per round for 14 rounds
(seed 42), fitting the next independent Gaussian proposals to the best
eight. The score uses RMS-normalized absolute log-power differences across
48 mel bands and a mean absolute pitch-step penalty of 0.00012 per wheel
unit. The waveform is from track 102. The optimization target is another
training take from track 107. Replay all three saved SMFs through the CPU
mixer and require every gated PCM frame to match the GPU. The local
`wheel-probe/compare.wav` order is target, flat, free and limited.

| Wheel | Diagnostic distance | Largest step |
| --- | ---: | ---: |
| Flat | 6.2047 dB | 0 cents |
| Free | 5.9876 dB | 161.62 cents |
| Limited | 6.0696 dB | 25 cents |

On listening, the two searched versions retained much of the source
inflection. Neither convincingly reproduced the target's emphasis. The
smallest distance allowed a large jump. Compare smoother controls and
joint timing and sample changes in subsequent experiments. These numbers
measure a single fitted word using a diagnostic loss. They cannot establish
text prediction quality or be compared to the frozen sentence medians.

### Inspecting segmentation changes

Run `python tools/corpus.py inspect > local/candidate-inventory.json` to
measure the rebuilt inventory. Compare the per-book counts, durations,
missing IDs and unknown phone counts with prior runs. The original
`protocol/inventory.json` and four excerpt files remain unchanged.
The new `protocol/isolated-inventory.json` binds each reviewed manifest
digest to the SHA-256 of the corresponding original protocol. An
unreviewed or incomplete inventory fails the audit and cannot be merged.
An isolated build keeps all four manifests under each book's
`alignment/` directory. Do not regenerate the additional books' test
selections with the historical reserve script.

Run `python tools/natural_variation.py guide-to-men` to compare Cori's
natural repetitions of the middle word in identical three-word contexts.
Pair consecutive occurrences in clip ID order, at most one per clip for
each trigram. Exclude unknown phones, gaps over 35 ms, and middle words
shorter than 25 ms. Use the reference word metric and voiced-frame
pitch estimator. In 439 Guide pairs, the median differences were 5.87 dB,
200.53 cents (3,356 of 3,623 voiced frames comparable) and 20 ms.
The 90th percentiles were 8.09 dB, 594.63 cents and 80 ms. These pairs
are mostly common words. Context outside the trigram, stress, alignment
and pitch tracking can differ. Use this sample to calibrate the metrics. Model errors and listening
acceptance still require independent checks.

## Isolated four-book rebuild results

The clean trixie run used four independent recognition workers (two
when resuming Frankenstein) and two MFA jobs per split. The Guide repeat
with two recognition workers matched byte for byte. Raw audio checksums
and alignment files remain local. The verified merge contains 6,488 unique
training clips on 108 tracks, totalling 64,319.084 seconds. The nine
excluded tracks contributed no training rows, decoded links or grids.
The 48 locked excerpts all resolved in the MIDI evaluation selector.
The SHA-256 of the merged clips.json is
`5cb086026ef7dd2dfe82d399ee8ba8e8b1516552331657d3189f33e36a625efa`.

| Book | Aligned clips | Hours | Skipped | Unknown phone intervals | Clip change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frankenstein | 2,300 | 6.365 | 0 | 1,157 | −2 |
| A Guide to Men | 397 | 1.037 | 0 | 330 | 0 |
| The War of the Worlds | 2,078 | 5.731 | 0 | 1,332 | −1 |
| Black Beauty | 1,713 | 4.733 | 1 | 575 | +1 |

The missing Black Beauty alignment is 320-0013. Keep that clip out of
training. Exclude regions with unresolved phones from sample selection.
The isolated manifests have different hashes from the historical four
because of the revised recognition and locked chapter cuts. The original
protocols are still required and unchanged. The counts do not establish
exact historical alignment or phaseprotect PCM reconstruction.

The same natural-variation diagnostic as above produced these medians.

| Book | Word pairs | Paired / reference voiced frames | Mel dB | F0 cents | Duration ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frankenstein | 3,714 | 27,088 / 29,834 | 5.77 | 148.48 | 20 |
| A Guide to Men | 439 | 3,356 / 3,623 | 5.87 | 200.53 | 20 |
| The War of the Worlds | 3,161 | 20,738 / 23,028 | 5.41 | 136.75 | 20 |
| Black Beauty | 4,501 | 32,597 / 36,200 | 5.91 | 194.10 | 20 |

The 5 dB and 100 cent targets are stricter than the observed differences
between natural readings for all four books. Keep them as experimental
targets and investigate outliers by ear. Common short words dominate
these comparisons and many valid readings can fit one text.
