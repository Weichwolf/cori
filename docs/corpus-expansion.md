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
| [The Wind in the Willows v5](https://librivox.org/the-wind-in-the-willows-by-kenneth-grahame-3/) (7304) | `wind_willows_1306_librivox` | Gutenberg 27805 | Whispered reading. Sections 1–10 for whisper research, 11–12 for whispered development. |
| [A Christmas Carol v7](https://librivox.org/a-christmas-carol-version-7-by-charles-dickens/) (9239) | `christmas_carol_7_1410_librivox` | Gutenberg 46 | Whispered whole-book evaluation, all five staves held out |
| [The Secret Agent v2](https://librivox.org/the-secret-agent-by-joseph-conrad-2/) (10425) | `secretagent_1607_librivox` | Gutenberg 974 | Sections 1–10 inventory, 11–15 development |
| [Wonderful Adventures of Mrs. Seacole in Many Lands](https://librivox.org/wonderful-adventures-of-mrs-seacole-in-many-lands-by-mary-seacole/) (7967) | `adventures_mrsseacole_1407_librivox` | Gutenberg 23031 | Sections 1–14 inventory, 15–19 development |
| [The Moving Picture Girls](https://archive.org/details/mpgs_0903_cs) (2433) | `mpgs_0903_cs` | Gutenberg 19171 | Sections 1–20 inventory, 21–25 development |

The [Seacole continuation](../experiments/reports/neural-seacole-inventory.md)
tests this memoir as a second source of added acoustic targets with a
matched update budget.

In the Willows edition, Cori deliberately whispers the entire book.
Use it to study whispered delivery and keep its results separate from
voiced narration. The low level and sparse F0 measurements in the pilot
reflect that delivery. [LibriVox production notes](https://librivox.org/the-wind-in-the-willows-by-kenneth-grahame-3/)

Match chapter MP3 names to the extended LibriVox section
feed and check file size and MD5 against Internet Archive metadata.
Keep the original MP3s, exact e-book and manifest under
`local/cori-speech/catalog-92/sources/wind-willows-v5`.
The active model and four-book corpus still use the existing split.
Align the pilot separately and check its text coverage before using
the inventory sections for fitting. Compare a short pilot against
the current four-book training recipe before scaling.

Use the Dickens book for an audiobook-length whispered evaluation and
shorter whispered dialogue excerpts. Hold out all five staves. Render
the chosen candidate before opening the reference audio. Keep the text under
`local/cori-speech/catalog-92/sources/christmas-carol-v7`.

## Willows pilot

Use Gutenberg 27805 as the transcript. Exclude illustration captions and
chapter announcements from the cuts. Reserve sections 11–12 before any
fitting. [The development panel](../experiments/protocols/willows-development.json)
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
PYTHONPATH="$asr/deps" python -m training.corpus.prepare_willows "$base" "$inv" \
  local/cori-speech/vosk-model-small-en-us-0.15 --whisper-model "$asr/small-en"
mfa align "$inv/clips" english_uk_mfa english_mfa "$inv/mfa-aligned" \
  --num_jobs 4 --single_speaker --temporary_directory "$inv/mfa-work" --clean
ln -s "$inv/mfa-aligned/cori" "$inv/textgrids"
python -m training.corpus.control_data "$inv" "$inv/control-all" --jobs 4
python -m training.corpus.control_clause "$inv" "$inv/control-all" "$inv/clause-units.json"
python -m training.corpus.reading_data "$inv" "$inv/clause-units.json" "$inv/mel22"
python -m experiments.neural.willows_trials "$base/four-book-baseline"
python -m experiments.neural.willows_trials "$base/five-book-pilot" --willows "$inv"
python -m experiments.evaluation.willows_panel "$base/book.txt" "$base/frozen-panel" \
  --model parent local/cori-speech/neural/neural.pt \
  --model old-573 "$base/four-book-baseline/573/neural.pt" \
  --model old-574 "$base/four-book-baseline/574/neural.pt" \
  --model mixed-573 "$base/five-book-pilot/573/neural.pt" \
  --model mixed-574 "$base/five-book-pilot/574/neural.pt"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
  "$base" "$base/frozen-panel" "$base/reference-score" --whisper-model "$asr/small-en"
```

To repeat the level-matched arm, link the same `control-all` and
`clause-units.json` into a new working directory. Write its `mel22`
using `reading_data.py --gain-db 18.63`. Point `willows_trials.py`
at that directory and freeze the new checkpoints with
`willows_panel.py`. The scorer can read the previous alignment
through `--aligned-reference` after verifying the new render manifest.

## Recording screen and Secret Agent pilot

Screen two 30-second windows at +60 seconds from each catalogue
project's first and middle recording. Use original uploader MP3s.
When the catalogue points to a bitrate derivative, follow the archive's
original-file metadata. Small range downloads suffice for the screen.
The four existing books use the first and middle inventory recordings
as controls. Use inventory recordings for the screen.

| Cori source | 150–400 Hz power share | Active RMS dBFS | Pitch-tracked frames |
|---|---:|---:|---:|
| Four-book training sources | 48–77% | −23.2 to −17.0 | 43–53% |
| The Secret Agent v2 | 41–43% | −21.3 to −21.1 | 47–50% |
| The Scarlet Letter v2 | 53–57% | −22.0 to −20.5 | 48–50% |
| Wonderful Adventures of Mrs. Seacole | 45–47% | −22.4 to −21.5 | 50–52% |
| Willows v5, whispered | 1.6–2.1% | −41.6 to −41.4 | 2–4% |

The full screen includes 13 projects. Select The Secret Agent for its
substantial dialogue and narration, clean transcript mapping, and
voicing and recording level comparable to the trained corpus. On this
sample its low-band power remains below the four-book control range.
Delivery and recording conditions can vary by chapter. Audition
the selected sources separately.

Pin Gutenberg 974. Inventory contains complete chapters I–X. Reserve
XI–XIII, which cover archive sections 11–15 because XI and XII each span
two files. The [development protocol](../experiments/protocols/secret-agent-development.json)
fixes eight paragraphs of XIII before extracting any reference audio.
The complete chapter is also available for long-form text-only playback.

Train two seeds with 300 updates and the same frozen reader and Vocos
decoder. Compare the prior four-book continuation with matched runs
that source every fourth batch from either five alternating inventory
chapters (I, III, V, VII, IX) or all ten. Same-book subsets help separate
data coverage from recording quality. Both arms keep pitch and timing
fixed for this acoustic comparison.

The location pass recovered 2,028 excerpts spanning 5.66 hours.
All emitted a phone and word grid. After lexical matching and phone
validation, 1,914 clips contribute 6,246 clauses, 42,566 words,
and 4.01 hours. The five-chapter subset contributes 2,831 clauses,
19,582 words, and 1.86 hours. Every retained phone belongs to the
parent vocabulary.

Chapter XIII produced 20 minutes 20.79 seconds of valid mono PCM
from book text alone in 47.84 seconds wall time on the RTX 3060.
The peak was 17,897 PCM counts and the longest run below −45 dBFS
was 1.78 seconds at a 20 ms analysis resolution. A fresh contemporary
passage also rendered on the CPU with CUDA hidden. These checks
validate the playback path and duration, with no listening verdict.

Use the catalogue snapshot and local Whisper dependency setup above.
The fetcher verifies original-file checksums and leaves out the
reserved recordings in its default mode.

```sh
base="$PWD/local/cori-speech/catalog-92/sources/secret-agent-v2"
inv="$base/inventory"
python -m training.corpus.screen_catalogue local/cori-speech/catalog-92/source-screen \
  10425 9288 7967 9783 6973 1868 1535 4247 22230 19079 21236 20087 7304
python -m training.corpus.fetch_catalogue_book secret-agent "$base"
PYTHONPATH="$asr/deps" python -m training.corpus.prepare_willows "$base" "$inv" \
  local/cori-speech/vosk-model-small-en-us-0.15 --edition secret-agent --whisper-model "$asr/small-en"
# Run MFA, control_data, control_clause, and reading_data as above on "$inv".
python -m experiments.neural.willows_trials "$base/five-chapters" --edition secret-agent \
  --inventory "$inv" --tracks 501 503 505 507 509
python -m experiments.neural.willows_trials "$base/ten-chapters" --edition secret-agent --inventory "$inv"
```

Use `--edition secret-agent` when freezing the development panel and
scoring it. Fetch `--development 15` only after all candidate renders
are frozen. Extend the forced-alignment dictionary for names using
text-based UK G2P. Render candidates with the original dictionary
before aligning the reference.

### Results

All eight frozen controls are identical across the seven checkpoint
variants. Six paragraphs were scored after exact lexical validation
of the reference alignment. Two paragraphs had low text-anchor
coverage. Extending one reference window with a known adjacent word
let MFA recover a paragraph whose first name differed in recognition.
The strict five-paragraph subset showed the same trend.

| Training mix | Secret Agent word mel dB, seeds 573 / 574 | Four-book word mel dB, seeds 573 / 574 |
|---|---:|---:|
| Starting checkpoint | 5.669 | 5.314 |
| Four books | 5.731 / 5.714 | 5.367 / 5.376 |
| Four books and 1.86 hours | 5.584 / 5.642 | 5.333 / 5.357 |
| Four books and 4.01 hours | 5.608 / 5.639 | 5.327 / 5.361 |

On the 442 reserved words, the five-chapter arm's mean passage
mel change versus the parent was −0.072 and −0.037 dB. Paired
passage bootstrap intervals were [−.098, −.046] and [−.063, −.010].
The ten-chapter arm improved the same statistic by 0.062 and 0.022 dB
and gave a slightly higher mean error than the five-chapter arm for
both seeds. At this fixed budget, adding examples from the new
recording helped on its own chapter. Increasing data availability
from five to ten chapters yielded no consistent additional gain.
The older panel's median increased slightly from the parent for all
continuations, while the new-data variants improved its 90th percentile
from 7.192 to 7.099–7.130 dB. The added data are ready for prosody and
timing experiments under the frozen split.

All arms had 24.07 ms median word duration error on Secret Agent.
Pitch error on common voiced points remained 110–117 cents. The original
archive section runs 20 minutes 8.14 seconds with its announcements.
The full text-only render and short CPU comparison are local.
Model-side listening was unavailable.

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
