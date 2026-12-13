# Corpus and reproducible data preparation

Cori trains on English audiobook readings by Cori Samuel. The four-book
baseline uses the following LibriVox editions.

| Book | Archive identifier | Gutenberg | Reserved global track IDs |
| --- | --- | ---: | --- |
| Frankenstein (1818) | `frankenstein_cs_librivox` | 41445 | 6, 13, 22 |
| A Guide to Men | `guidetomen_1002_librivox` | 30630 | 103, 109 |
| The War of the Worlds v3 | `waroftheworlds_ver3_1710_librivox` | 36 | 203, 218 |
| Black Beauty v2 | `blackbeauty_0910_librivox` | 271 | 305, 337 |

Track 6 is for development. Tracks 13 and 22 of Frankenstein contain
the [locked regression excerpts](../experiments/protocols/frankenstein.json).
The four additional neural development tracks are 5, 110, 211 and 326.
The [corpus expansion catalogue](corpus-expansion.md) describes the added
inventory and independently reserved books and chapters.

## Fetch, align and audit

Run with the project environment and a separate Montreal Forced Aligner
3.3.10 installation. Put `mfa`, FFmpeg and curl on PATH. Vosk locates
text in recordings. MFA aligns the located text with the UK pronunciation
dictionary. Keep audio and downloaded models under `local/`.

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
python -m training.corpus.corpus fetch
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip -o "$work/vosk.zip"
unzip -q "$work/vosk.zip" -d "$work"
python -m training.corpus.corpus prepare --recognizer "$work/vosk-model-small-en-us-0.15" --jobs 2
python -m training.corpus.verify_cuts
python -m training.corpus.corpus audit
python -m training.corpus.corpus merge
```

The fetcher verifies archive MP3 sizes and hashes. The source check
re-decodes the eight reserved original tracks, verifies the 48 frozen
clips and checks their transcripts. Investigate any drift before updating
the inventory. The audit checks the isolated alignment manifests against
the recorded [inventory ledger](../experiments/protocols/isolated-inventory.json).

## Train and evaluate

Follow the [neural training guide](control-lab.md) for clause assembly,
acoustic model fitting and text-only evaluation. Fit only inventory
chapters. Keep punctuation and complete clauses. Before scoring, freeze
test predictions and waveforms from text alone. Keep the referenced
recordings, generated WAVs and comparison files under `local/`.

Evaluate pitch, word duration, spectral distance, strong harmonicity
and continuity together with level-matched listening. Use current
out-of-corpus text as well as reserved audiobook passages. Recognition
can locate text for alignment. Listening determines whether the speech
is natural and matches the reader.
