# Cori Samuel solo catalogue and expansion

On 2026-12-13 the LibriVox solo filter returned 30 complete English
projects for reader 92. The extended feeds identify Cori as the sole
reader of each of the 443 listed sections, totaling 148.49 hours at
catalogue durations. This includes the four existing corpus books
and counts raw recording time. The local snapshot is
`local/cori-speech/catalog-92/solo-english.json`.
[Reader catalogue](https://librivox.org/reader/92) · [LibriVox API](https://librivox.org/api/info)

For *Beyond Good and Evil* version 2 the API reports 11 sections in its
summary and lists 12, numbered 0–11 including the preface. Every
listed section credits Cori alone. [Project page](https://librivox.org/beyond-good-and-evil-by-friedrich-nietzsche-2/)

## Selected sources

| LibriVox project | Archive item | Text edition | Assignment |
|---|---|---|---|
| [The Wind in the Willows v5](https://librivox.org/the-wind-in-the-willows-by-kenneth-grahame-3/) (7304) | `wind_willows_1306_librivox` | Gutenberg 27805 | Sections 1–10 inventory candidate, 11–12 development |
| [A Christmas Carol v7](https://librivox.org/a-christmas-carol-version-7-by-charles-dickens/) (9239) | `christmas_carol_7_1410_librivox` | Gutenberg 46 | Whole-book evaluation, all five staves held out |

The Wind in the Willows pilot adds character dialogue and descriptive
narration. Match chapter MP3 names to the extended LibriVox section
feed and check file size and MD5 against Internet Archive metadata.
Keep the original MP3s, exact e-book and manifest under
`local/cori-speech/catalog-92/sources/wind-willows-v5`.
The active model and four-book corpus still use the existing split.
Align the pilot separately and check its text coverage before using
the inventory sections for fitting. Compare a short pilot against
the current four-book training recipe before scaling.

Keep the Dickens book outside fitting, adaptation and model selection.
Use its text to define and freeze an audiobook-length test and
shorter dialogue excerpts. Render the chosen candidate before opening
the reference audio. Keep the text under
`local/cori-speech/catalog-92/sources/christmas-carol-v7`.

## Willows pilot

Use Gutenberg 27805 as the transcript. Exclude illustration captions and
chapter announcements from the cuts. Reserve sections 11–12 before any
fitting. [The development panel](../protocol/willows-development.json)
specifies eight paragraphs by text position and pins the edition hash.

Compare Vosk and a GPU Whisper small.en locator using the same strong
text-anchor and punctuation requirements. Both locators supply timestamps.
The training labels come from the book and the UK dictionary, with phone
and word boundaries from Montreal Forced Aligner. Use the 44.1 kHz
decoder output from the original MP3 for acoustic targets. The local
Whisper locator boosts quiet inputs and places its windows near low-energy
points. This input processing is confined to locating text.
[Whisper implementation](https://github.com/SYSTRAN/faster-whisper) · [MFA alignment benchmarks](https://mfa-models.readthedocs.io/en/latest/benchmarks/english_alignments.html)

Both locators used the same ten inventory chapters and the same
punctuation and anchor filters. Whole-chapter text agreement is the
median token SequenceMatcher ratio. Clip agreement counts anchors
against the longer of the printed span and the recognized span.

| Locator | Chapter text agreement | Located clips | Located audio | Median clip agreement |
|---|---:|---:|---:|---:|
| Vosk small English | .745 | 334 | 0.61 h | .950 |
| Windowed Whisper small.en | .950 | 1,393 | 3.88 h | 1.000 |

MFA emitted word and phone grids for all 1,393 Whisper-located clips.
The final 1,214 clips contain 4,352 punctuation-bounded clauses with
matching aligned words and supported phone labels. They contribute
25,973 words and 2.90 hours of usable acoustic targets, grouped into
1,999 training units. Every phone used by the pilot is in the parent
vocabulary.

Run the existing decoder continuation twice on the four-book inventory
and twice with one in four updates from the new inventory. Use the same
parent, seeds and step counts. The three mel decoder modules are
trainable. The prosody, timing and rendering models are fixed. This
pilot can expose changes in acoustic reproduction before committing to a
full text and prosody model retrain. It measures specific changes in the
training mix with a fixed compute budget. A scaling curve would require
more data levels and architectures.

The new book was recorded at a very different level and spectral
balance. Sample up to 1,000 inventory clips per corpus with NumPy seed
479, excluding the original development tracks. Compute RMS over
voiced speech frames and take the median across clips. The four-book
median was −20.26 dBFS and the Willows median was −38.89 dBFS.
An additional matched run applied +18.63 dB once before mel
extraction, using those two inventory statistics. This preserved
within-clip dynamics. In a 30-second window starting at 60 seconds
in each inventory chapter, the median power share between 150 and
400 Hz was 1.40%, with all ten chapters between 0.93% and 2.14%.
Two example original-corpus clips had 55% and 52% in that band.
Broadband gain cannot account for that spectral difference.

### Pilot results

Each continuation used 300 GPU updates, batch budgets of 4,096 frames,
an AdamW learning rate of 0.00005, and seeds 573 and 574. The mixed runs
used one new-book batch every four updates. All runs render with Vocos
and the same text models. Freeze text-derived model audio before
locating the reference passages. Six of eight reserved paragraphs met
the endpoint and alignment requirements, covering 386 words. Match
active RMS before spectral scoring on that panel. The older regression
panel covers 64 passages and 1,869 words. These are within-panel
comparisons with different recording conditions.

| Training mix | Four-book word mel dB, seeds 573 / 574 | Willows word mel dB, seeds 573 / 574 | Four-book relative word level dB, seeds 573 / 574 |
|---|---:|---:|---:|
| Starting checkpoint | 5.314 | 10.636 | 1.715 |
| Four books | 5.367 / 5.376 | 10.350 / 10.237 | 1.799 / 1.777 |
| Four books and original Willows level | 5.543 / 5.554 | 9.893 / 9.808 | 2.097 / 2.090 |
| Four books and calibrated Willows level | 5.402 / 5.403 | 9.721 / 9.683 | 1.826 / 1.854 |

The mixed models approached the spectral balance of the new recording.
Calibration reduced their regression on the earlier books but did
not recover the starting checkpoint's median. Timing was fixed across
arms. The Willows reference yielded only 18 valid F0 points, with 11
or 14 shared by all candidates in each comparison. This is too little
support for a pitch conclusion. Retain the aligned data for a separate
timing experiment. Prioritize books with the selected voice's acoustic
bandwidth for the next timbre trial. The active checkpoint was left at
the baseline. Level-matched reference/candidate audio is local.
Model-side listening was unavailable.

Use the lab environment and the pinned
[small.en model](https://huggingface.co/Systran/faster-whisper-small.en/tree/d1d751a5f8271d482d14ca55d9e2deeebbae577f).
Store `config.json`, `model.bin`, `tokenizer.json`, and `vocabulary.txt`
under `local/whisper-align/small-en`. Install `faster-whisper==1.2.1` and
`ctranslate2==4.9.3` into the local dependency directory.
The GPU locator uses CUDA 12 cuBLAS and cuDNN 9 from the installed PyTorch
environment. The paths below are for Python 3.13.

```sh
. local/env.sh
base="$PWD/local/cori-speech/catalog-92/sources/wind-willows-v5"
inv="$base/windowed-inventory"
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python tools/prepare_willows.py "$base" "$inv" \
  local/cori-speech/vosk-model-small-en-us-0.15 --whisper-model "$asr/small-en"
mfa align "$inv/clips" english_uk_mfa english_mfa "$inv/mfa-aligned" \
  --num_jobs 4 --single_speaker --temporary_directory "$inv/mfa-work" --clean
ln -s "$inv/mfa-aligned/cori" "$inv/textgrids"
python sounds/speech/control_data.py "$inv" "$inv/control-all" --jobs 4
python sounds/speech/control_clause.py "$inv" "$inv/control-all" "$inv/clause-units.json"
python sounds/speech/reading_data.py "$inv" "$inv/clause-units.json" "$inv/mel22"
python tools/willows_trials.py "$base/four-book-baseline"
python tools/willows_trials.py "$base/five-book-pilot" --willows "$inv"
python tools/willows_panel.py "$base/book.txt" "$base/frozen-panel" \
  --model parent local/cori-speech/neural/neural.pt \
  --model old-573 "$base/four-book-baseline/573/neural.pt" \
  --model old-574 "$base/four-book-baseline/574/neural.pt" \
  --model mixed-573 "$base/five-book-pilot/573/neural.pt" \
  --model mixed-574 "$base/five-book-pilot/574/neural.pt"
PYTHONPATH="$asr/deps" python tools/willows_score.py \
  "$base" "$base/frozen-panel" "$base/reference-score" --whisper-model "$asr/small-en"
```

To repeat the level-matched arm, link the same `control-all` and
`clause-units.json` into a new working directory. Write its `mel22`
using `reading_data.py --gain-db 18.63`. Point `willows_trials.py`
at that directory and freeze the new checkpoints with
`willows_panel.py`. The scorer can read the previous alignment
through `--aligned-reference` after verifying the new render manifest.

## Refresh the catalogue

Request both pages of the same solo filter used by the reader page.
Read each project ID from its catalogue page's RSS link. Retrieve
each extended feed by ID and inspect the section-level language and
reader IDs. The scan should check pagination when the catalogue grows.

```sh
curl -fsSL -H 'X-Requested-With: XMLHttpRequest' \
  'https://librivox.org/reader/get_results?primary_key=92&search_category=reader&sub_category=&search_page=1&search_order=catalog_date&project_type=solo'
curl -fsSL 'https://librivox.org/api/feed/audiobooks/?id=7304&extended=1&format=json'
```
