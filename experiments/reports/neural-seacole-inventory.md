# Acoustic continuation on Seacole

Add Cori Samuel’s solo reading of Mary Seacole’s first-person memoir.
The [LibriVox edition](https://librivox.org/wonderful-adventures-of-mrs-seacole-in-many-lands-by-mary-seacole/)
has 19 tracks, one per chapter. Use [Gutenberg 23031](https://www.gutenberg.org/ebooks/23031).
Reserve chapters XV–XIX and use chapters I–XIV for fitting. The verified
files are the archive originals. The [development protocol](../protocols/seacole-development.json)
pins the text and six complete paragraphs each from chapters XV and XVII,
selected by hashed index among paragraphs of 35–150 words.

The 14 fitting tracks contain 4.34 hours of recorded audio. The existing
Whisper locator found 1,146 clips and 3.24 hours with complete text
boundaries. Median clip text anchor coverage was 1.00. Phoneme and word
alignments come from MFA with the UK dictionary. The added pronunciations
are generated from normalized word tokens. Mel targets use the original
MP3 decoded at 44.1 kHz and resampled to the reader’s acoustic clock.
After matching the aligned words and filtering incomplete clauses,
1,093 clips contribute 4,304 clauses, 33,573 words and 2.99 hours of
training frames. All 14 inventory chapters contribute material. The
1,120 development words have no exact twelve-word sequence in the
fitting transcripts.

On one 30-second probe per inventory chapter, the median active RMS was
−21.72 dBFS and the 150–400 Hz band held a median 45.9% of signal power.
Use the original recording level for acoustic fitting.

## Fit

Warm start both arms from the [combined reader](neural-combined-readers.md)
at seed 573. Freeze pronunciation, timing, pitch and level. Use the same
three trainable acoustic components, 4,096-frame batch budget, 1,200
updates and seeds 781 and 782. Use the upper-band weighting from the
[spectral target study](neural-spectral-targets.md), with lower-frequency
targets closer to the starting checkpoint. Fit on complete sentences or
contiguous punctuation-bounded clauses on the aligned phone clock.

| Arm | Original inventory | Secret Agent inventory | Seacole inventory |
| --- | ---: | ---: | ---: |
| Control | 75% | 25% | 0% |
| Mixed | 75% | 12.5% | 12.5% |

The mixture alternates the source of every fourth batch. The old batches
and the Secret Agent batches on their shared steps use matched random
draws. The starting checkpoint is a third comparison. This isolates the
effect of replacing some Secret Agent examples with new recording and
text coverage.

Each continuation changed 1,138,640 acoustic weights. The Seacole
inventory supplies 1,436 intact training units. The inner check uses
the same 24 batches from the original split for every fit. The fit
durations include these checks but exclude corpus loading. The control
ran concurrently with the GPU transcript locator, so the wall times
do not measure relative model throughput.

| Arm | Inner mel MAE at 600 | At 1,200 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Control | .66528 / .66513 | .66473 / .66436 | 64.99 / 64.92 | 1,980 |
| Mixed | .66501 / .66491 | .66416 / .66386 | 40.54 / 38.86 | 2,276 |

Each pair lists seeds 781 and 782. The starting check was .66760 in
natural-log units.

## Text-only evaluation

Freeze and verify the renders before retrieving Seacole tracks XV and XVII.
All twelve new passages aligned. The earlier [Scarlet Letter preface](neural-waveform-pauses.md)
and [Secret Agent development panel](../protocols/secret-agent-development.json)
reuse their original alignments. The frame controls and gain envelopes are
byte-identical across all five readers on each panel. All readers use Vocos.

| Panel | Metric | Starting reader | Control 781 / 782 | Mixed 781 / 782 |
| --- | --- | ---: | ---: | ---: |
| Seacole (1,120 words) | Word mel error, dB | 5.357 | 5.377 / 5.355 | 5.343 / 5.338 |
| | F0 error, cents | 85.86 | 85.51 / 85.51 | 85.51 / 84.47 |
| | HNR error on strong voiced points, dB | 3.688 | 3.844 / 3.816 | 3.816 / 3.808 |
| Scarlet Letter (1,714 words) | Word mel error, dB | 5.618 | 5.626 / 5.607 | 5.606 / 5.599 |
| | F0 error, cents | 119.44 | 120.83 / 119.44 | 119.44 / 119.44 |
| | HNR error on strong voiced points, dB | 3.659 | 3.745 / 3.739 | 3.732 / 3.730 |
| Secret Agent (442 words) | Word mel error, dB | 5.579 | 5.583 / 5.573 | 5.610 / 5.566 |
| | F0 error, cents | 119.44 | 119.44 / 116.76 | 117.82 / 116.76 |
| | HNR error on strong voiced points, dB | 3.702 | 3.680 / 3.665 | 3.638 / 3.542 |

The table pools words or shared pitch phase samples and reports medians.
Median word duration errors are 21.95, 27.51 and 24.07 ms respectively.
Average the two seeds within each passage and then weight passages equally
when comparing arms. The mixed fit changes mean passage word mel error by
−.027 dB [−.031, −.024] on Seacole, −.013 dB [−.016, −.009] on Scarlet
Letter and −.004 dB [−.010, +.003] on Secret Agent versus the control.
These are descriptive 95% passage bootstrap intervals. Passages within
one chapter share a recording and reading context.

Relative to the starting reader, the mixed fit gains .015 and .022 dB in
mean passage mel distance on Seacole and Scarlet Letter. Its strongly
voiced harmonicity error increases by .088 and .061 dB on those panels.
The added data produces a small spectral gain at the tested mix. It
leaves Scarlet Letter's pitch error above the 100-cent target.

`717-001` has the largest spectral improvement over the matched
control. `715-003` has the largest harmonicity regression against the
starting reader. The local original-first comparisons include a control
and mixed render at matched levels. Two newly written contemporary
passages have shuffled, level-matched pairs. Direct listening audio was
unavailable to the reviewer. The magnitude of any audible change remains
open.

The seed 781 mixed checkpoint rendered a 2.89-second standalone WAV on
CPU. It emitted its first PCM at 3.60 seconds with stdin open, before the
second sentence was sent. The 361,984 output bytes matched the result
when both sentences were available at startup.

## Reproduction

Run in the lab environment with the catalogue and pinned Whisper
dependencies from [corpus expansion](../../docs/corpus-expansion.md).

```bash
. local/env.sh
r=local/seacole-inventory
b="$PWD/local/cori-speech/catalog-92/sources/seacole"
i="$b/inventory"
s=local/cori-speech/catalog-92/sources/secret-agent-v2
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$r"
python -m training.corpus.fetch_catalogue_book seacole "$b"
PYTHONPATH="$asr/deps" python -m training.corpus.prepare_willows "$b" "$i" \
    local/cori-speech/vosk-model-small-en-us-0.15 --edition seacole --whisper-model "$asr/small-en"
python - "$i" <<'PY'
from pathlib import Path
import subprocess
import sys
from training.corpus.prepare_corpus import WORD, clean
from training.corpus.realign_book import extend

root = Path(sys.argv[1])
words = {word for lab in (root/"clips/cori").glob("*.lab")
         for word in WORD.findall(clean(lab.read_text())) if word.isalpha() or "'" in word}

def mfa(*args):
    subprocess.run(["mfa", *args], check=True)

extend(Path("local/cori-speech/hard20/pronunciation.dict"), words, root, mfa, {})
PY
mfa align "$i/clips" "$i/enriched.dict" english_mfa "$i/mfa-aligned" \
    --num_jobs 6 --single_speaker --temporary_directory "$i/mfa-work" --clean
ln -s "$i/mfa-aligned/cori" "$i/textgrids"
python -m training.corpus.control_data "$i" "$i/control-all" --jobs 6
python -m training.corpus.control_clause "$i" "$i/control-all" "$i/clause-units.json"
python -m training.corpus.reading_data "$i" "$i/clause-units.json" "$i/mel22"
parent=local/combined-readers/models/combined-573.pt
fit=(--parent "$parent" --inventory "$s/inventory" --edition secret-agent \
    --steps 1200 --seeds 781 782 --spectral-target upper)
python -m experiments.neural.willows_trials "$r/control" "${fit[@]}"
python -m experiments.neural.willows_trials "$r/mixed" "${fit[@]}" --supplement seacole "$i"
models=(--model parent "$parent")
for arm in control mixed; do
    for seed in 781 782; do models+=(--model "$arm-$seed" "$r/$arm/$seed/neural.pt"); done
done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/seacole-frozen" \
    --edition seacole "${models[@]}"
python -m training.corpus.fetch_catalogue_book seacole "$b" --development 15 17
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/seacole-frozen" "$r/seacole-scored" --edition seacole \
    --accents --harmonics --whisper-model "$asr/small-en"
```

For the other panels, use the same checkpoint arguments with their
edition and protocol. Score with their earlier `--aligned-reference`
folders after verifying the frozen renders.
