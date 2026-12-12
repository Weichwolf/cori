# Reproducible one-part bank experiments

Use the isolated four-book training merge from [the handoff](handoff.md).
Record both the bank and the text-side artifacts before changing the
sample selection. Keep generated files under local/.

## Direct builder baseline

Run from the repository root after activating the corpus environment.
Each destination must be fresh. The two builds read the same frozen
training merge in independent Python processes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work="$PWD/local/cori-speech"
corpus="$work/four-books"
for name in base base-repeat; do
    bank="$work/$name"
    python sounds/speech/build_bank.py "$corpus" "$corpus/textgrids" "$bank" --budget 30000000
    python sounds/speech/train_prosody.py "$corpus" "$corpus/textgrids" "$bank/prosody.json"
    cp "$MFA_ROOT_DIR/pretrained_models/dictionary/english_uk_mfa.dict" "$bank/pronunciation.dict"
    (cd "$bank" && sha256sum bank.json prosody.json pronunciation.dict units/*.wav) > "$work/$name.sha256"
    python sounds/speech/phrase_pitch.py "$corpus" "$work/$name-pitch.json" --jobs 3 --reference-book 0
    voice="$work/$name-finished"
    python sounds/speech/finish_bank.py "$corpus" "$bank" "$work/$name-pitch.json" "$voice"
    (cd "$voice" && sha256sum *.json *.dict units/*.wav) > "$voice.sha256"
    python tools/check_bank.py "$voice" > "$work/$name-playback.json"
done
cmp "$work/base.sha256" "$work/base-repeat.sha256"
cmp "$work/base-pitch.json" "$work/base-repeat-pitch.json"
cmp "$work/base-finished.sha256" "$work/base-repeat-finished.sha256"
cmp "$work/base-playback.json" "$work/base-repeat-playback.json"
```

The audit checks allowed selector, velocity and key combinations, WAV
root keys, rates, lengths, PCM endpoints and storage accounting. It writes
batches of up to 64 sequential notes to Standard MIDI, checks the decoded
region order and one-shot coverage, and renders each file twice through
the Python CPU player. The output digest includes the WAV headers and
PCM in batch order. Free-standing notes exercise each mapping. Passage
tests still need to cover interactions between overlapping notes, bends,
releases and other controllers.

The historical reference occupies 2,880 addresses and includes 1,099
half-rate regions, 220 held takes, 125 looped nuclei, 22 aspirated
releases and three inhalations. The audit compares file hashes, source
intervals, phone labels and page costs. Equal numeric filenames alone
say little about the actual sample content. The original audio is local
and the available comparison uses the published hashes and bank metadata.

## Four-book result on trixie

Both isolated builds gave the same 2,763 direct units. The direct builder
uses observed phone sequences, duration and edge pitch, and prioritizes
connected spans by incremental coverage. It covers 99.705% of observed
diphone occurrences with 1,335 of 1,739 types. Of the 958 longer regions,
765 contain three phones, 161 four, 28 five and four six. The direct
intermediate requires 30,072,469 bytes with prosody metadata. Finish the
bank before auditing playback.

* Recut three inventory breaths from the historical chapter offsets.
  Add 114 looped nuclei from long inventory vowels. Allocate by vowel
  frequency with diminishing returns, preferring stable pitch, level
  and coverage of several pitch registers. Blend the return and verify
  rising crossings and identical interpolator history.
* Set a three-semitone wheel range and oscillator detune 96. Train
  phrase pitch on 156,662 voiced words. Enable DIN scheduling.
* The initial sequential layout cut 8.2002 ms from the /d j/ unit
  before /j ʉ/ on key 107 during the long streaming check. Solve a
  linear assignment per velocity layer, minimizing potential adjacent
  equal-key joins with other layers. Repeating the sweep reduced this
  count to zero for distinct units. Repeated uses of the same unit
  and nonadjacent overlaps still require sequence-level checks.
* Pack eligible one-shots in order of relative energy above 9.92 kHz
  per saved page byte. Recut at crossings, update the anchor offsets
  and recompute JSON size after each batch. This retains 180 half-rate
  units including breaths. The high-band criterion is a heuristic.
* Both complete builds and their CPU replay audits matched byte for
  byte. All 2,880 addresses played. Sample pages including headers and
  terminal pages cost 28,131,840 bytes, catalogue alignment reserves
  405,504 and playback metadata adds 1,460,459 for **29,997,803 bytes**.
  The pronunciation dictionary stays on the text side. This is a Python
  layout estimate pending device verification.

The new bank shares 472 distinct labelled source intervals with the
historical bank, four at the same path. All numeric paths recur and zero
complete WAV hashes recur. Sample pages cost 48,048 fewer bytes. The new
selection uses fewer connected contexts and half-rate units and omits
the historical special held takes, releases and lexemes. The published
reference remains unchanged.

| Artifact | SHA-256 |
|---|---|
| bank.json | a3e04f4a0ab09601fb4a054c3cdfb5ff6f71fc65cd4668fc3183a9698f569cb9 |
| phrase-model.json | 0e98990540c078ecc124302119c5d468b91c70ebab2a4ac04aeb2cf1c1fca064 |
| address replay | 4361fc9db0dcd16f105b306ac0588205d36e61caf8da35412fbb5f8a138af5ec |

## Development listening

```sh
bank="$work/base-finished"
run="$work/bank-development"
src=sounds/speech
python "$src/check_stream.py" "$bank" "$work/bank-stream" --long-first
python "$src/book_cases.py" "$work/alignment" "$work/full-textgrids" "$bank" "$run" --development 12 --g2p english_uk_mfa
python "$src/measure_wire.py" "$bank" "$run"/*.mid
python "$src/realign_book.py" "$bank/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$run/audit" "$run" --alias reuss royce
python "$src/listening_report.py" "$run/audit"
```

Stream and file replay were byte-identical for 112 notes with a minimum
269 ms scheduling margin after startup. The 12 passages used 1,022
attacks without early releases. Maximum passage utilization was 23.02%.
For 345 matched words the median errors were 7.43 dB, 134.97 cents and
40 ms with 78.81% comparable voiced coverage. Five new and twelve
extended gaps exceeded 35 ms. Word pitch spread fell from 245 to 129
cents. The initial layout also scored 7.43 dB, 134.97 cents and 40 ms.

On direct A/B listening the initial 06-0007 breaks up around “he
retreated”. In the final layout 06-0034 sounds rushed, especially
“constraint and caprice”. The second “no one” repeats the flat contour.
06-0059 has a rough onset on “natural”, uneven vowels and conspicuous
pauses near “therefore”. No tested bank qualifies for audiobook listening
or the numerical targets. The minimum passing size remains unknown.
