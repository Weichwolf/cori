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
    python tools/check_bank.py "$bank" > "$work/$name-playback.json"
done
cmp "$work/base.sha256" "$work/base-repeat.sha256"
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
