# A fast reader with the selected dialogue clock

The optional local engine `neural-fast` runs the [upper-band reader with
word accents](neural-combined-readers.md) and the [anchored Vocos
projection](neural-vocos-band-anchor.md) at weight .35, seed 853. It
inherits the [continuous quote timing](neural-continuous-periods.md)
from the installed HiFi-GAN reader. Both use the same CLI and streaming
path. The earlier default and existing Core ML bundles stay unchanged.

~~~sh
python cori.py neural-fast "The lift stopped between floors."
printf '%s' '“Please stay. We need to talk.”' | python cori.py neural-fast --stream -o local/fast.wav
~~~

## Comparison design

Use five existing readers without further fitting. The tables use this order.

1. Installed is the current Inverted reader and HiFi-GAN.
2. Vocos switches only the installed waveform decoder to base Vocos.
3. Upper combines the upper-band acoustic model and word pitch head with HiFi-GAN.
4. Anchor uses the same controls as Upper with adapted Vocos. This is neural-fast.
5. Carry adds the [seven-book turn and continuation pitch](neural-quote-carry.md) to Anchor.

Verify frozen hashes, equal gains, identical non-pitch controls and
exact control equality for both decoder switches. Use common voiced
points and a common reference alignment across the five readings.
The full model hashes pin the decoder choices when using checkpoint mode.

## Whisper control

Reserve the complete [A Christmas Carol v7](../protocols/carol-development.json)
edition, project 9239, Cori Samuel reader 92, tracks 901–905. Verify the
five printed stave headings in Gutenberg 46. Select four narrative and
four dialogue paragraphs per odd stave by text hash. Freeze all 120
readings before fetching the three original MP3s. Keep the two even
staves unopened. Sixteen thousand five hundred ninety-six locator words
served only to locate passages. Seven paragraphs failed coverage or
endpoint checks. Scoring resumed from the 17 complete alignment grids
after the alignment process exited.

The original is intentionally whispered, as the catalogue description
also states. I heard clear whispering on “Scrooge never painted out”,
“Suppose it should not be done enough” and “An intelligent boy”.
Only 29 original pitch points were detected across 544 words against
3,753–3,787 in synthesis. The five readers all produce ordinary voiced
speech. Exclude this edition from the normal speech comparison. Its
pitch and harmonicity estimates are unsuitable for ranking the readers.

## Normal speech

Lock a second set of new printed paragraphs before scoring any ordinary
speech. Use the [Moving Picture Girls](../protocols/moving-pictures-reader-comparison.json),
[Secret Agent](../protocols/secret-agent-reader-comparison.json) and
[Seacole](../protocols/seacole-reader-comparison.json) development chapters.
Prioritize mixed dialogue, then narration, then pure quotation, ordering
within type by text hash. These are previously used chapters. Freeze all
160 readings before reference access. The second set uses the same five
checkpoints as the whisper comparison.

Of the 32 paragraphs, 11/15, 12/12 and 5/5 respectively were scorable.
One failed coverage, two had unresolved endpoints and one failed alignment.
The pooled medians cover 636 words and 3,878 shared voiced points.

| Median absolute error | Installed | Vocos | Upper | Anchor | Carry |
|---|---:|---:|---:|---:|---:|
| Level-adjusted log mel (dB) | 5.598 | 5.505 | 5.566 | 5.454 | 5.454 |
| Pitch (cents) | 130.2 | 129.7 | 124.9 | 122.8 | 123.3 |
| Duration (ms) | 22.54 | 22.54 | 22.54 | 22.54 | 22.54 |

Only duration meets the provisional thresholds. Giving each paragraph
equal weight instead, Anchor changes mean errors against Installed by
−0.179 dB mel [−0.215, −0.145], −6.14 cents [−11.56, −0.28] and
−0.225 dB harmonics-to-noise ratio [−0.455, −0.005]. Intervals are
paired 95% bootstrap percentiles over 10,000 paragraph draws with seed
1311. Paragraphs share chapters and recording conditions. With Anchor,
the mean pitch error rises from 101 cents in nine narrative paragraphs
to 253 cents in 19 with dialogue. Carry changes only three of the
scored readings. There is too little evidence for adopting it.

As an auditory check, resample to 16 kHz and average power over a word
using 25 ms Hann windows every 10 ms. Sum in 32 triangular bands equally
spaced on the ERB-rate scale between 100 and 7,500 Hz, raise to .3 and
normalize to unit sum. Half the L1 distance changes by −.0007
[−.0026, .0012] for Anchor against Installed. For repeated words in
different paragraphs of the same book, compare both originals and the
mean of the two corresponding prediction errors.

| Book | Pairs | Original to original | Installed | Anchor |
|---|---:|---:|---:|---:|
| Moving Picture Girls | 106 | .202 | .167 | .167 |
| Secret Agent | 352 | .162 | .129 | .130 |
| Seacole | 111 | .193 | .126 | .131 |

Context, reduction and boundaries vary. The comparatively small synthesis
errors could reflect averaging away real variation. This measure alone
cannot establish voice identity or equivalence to another take.

## Listening

I compared level-matched extracts including the largest pitch gains and
losses and high mel errors. The two main readers sound recognizably
similar to Cori in neutral narration. Both often lack her contrast
between a character and the surrounding narration.

* In Moving Picture Girls both shift the stress in “patented” toward
  the second vowel. In “Then we ARE going on the rural circuit?” the
  emphasis on “are” disappears, “rural” sounds like “rawl” and the
  pause before “asked Alice” drags. Carry raises the pitch of “Oh, I
  do hope” without capturing the soft, airy onset.
* In Secret Agent, the drop into “he called out rather sharply” is
  less distinct and “Upstairs” arrives late. Both readers stretch
  “asked Comrade Ossipon” and give the last vowel of the name too much
  weight. The emphasis on “was” in “It was as he had guessed” largely
  disappears. Carry made little audible difference around “tremendous
  headway” and “not looking at her”. The breath before “and with a
  face” sounds more subdued than the original.
* In Seacole the synthetic pause after “consequence” breaks a continuous
  phrase. Both readers lose the delighted upward inflection of “I should
  never have guessed it, Prince”. The transition from “countess” to
  “I am sure” sounds hurried and lacks the audible intake of breath.

I also heard 18 shuffled, level-matched readings of six fresh prompts
before decoding the labels. I preferred Installed on the lift (fuller,
less hiss) and whisper prompt (none actually whispered), Anchor or
Vocos on the cyclist, Carry on the seat dispute (lower character voice),
Anchor or Installed on the child (both still too flat), and slightly
preferred Anchor on the parcel. I heard no clear clicks or loops in
these samples. These are small subjective differences from a single
listener. Keep Installed as default and offer Anchor for CPU use.

## Runtime

One CPU thread, all six prompts, 29.77 s of speech per checkpoint.
Timing includes first inference and excludes checkpoint loading.

| Reader | Seconds | Real-time factor |
|---|---:|---:|
| Installed | 44.08 | 1.481 |
| Vocos | 4.58 | .154 |
| Upper | 42.55 | 1.429 |
| Anchor | 5.03 | .169 |
| Carry | 5.02 | .169 |

A separate CPU CLI process returned PCM while stdin was still open
after 3.52 s and finished in 8.26 s. Samples matched the concatenated
six Anchor renders. GPU text and stdin modes also agreed on the lift.
Startup still limits interactive use. This engine requires Vocos and
has no Core ML export.

## Reproduction

Use Bash in a fresh output directory with the local [decoder assets](neural-vocoder-alternatives.md#reproduction),
Anchor and Carry checkpoints linked above, the selected quote timing
reader and the three ordinary development editions already installed.
The original run reused cached isolated chapter word locations for the
ordinary books. With empty caches the scorer needs the local alignment
model and its dependencies.

~~~sh
set -eu
. local/env.sh
r=local/reader-comparison
b=local/cori-speech/catalog-92/sources/christmas-carol-v7
python -m training.corpus.fetch_catalogue_book carol "$b"
python -m experiments.neural.reader_comparison local/cori-speech/neural/neural.pt local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt local/quote-carry/carry.pt "$r"
opts=()
for m in installed vocos upper anchor carry; do opts+=(--model "$m" "$r/$m/neural.pt"); done
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/frozen" --edition carol --vocoder checkpoint "${opts[@]}"
python -m training.corpus.fetch_catalogue_book carol "$b" --development 1 3 5
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/local/whisper-align/deps:${PYTHONPATH:-}"
python -u -m experiments.evaluation.willows_score "$b" "$r/frozen" "$r/scored" --edition carol --whisper-model local/whisper-align/small-en --harmonics --gaps --accents --mel-breakdown
for stage in freeze score; do
 for e in moving-pictures secret-agent seacole;do
  b=$e
  if [[ $e == secret-agent ]];then b=$e-v2;fi
  src=local/cori-speech/catalog-92/sources/$b
  d=$r/$e
  mkdir -p $d
  flags=(--edition "$e" --protocol "experiments/protocols/$e-reader-comparison.json")
  if [[ $stage == freeze ]];then
   python -m experiments.evaluation.willows_panel "$src/book.txt" "$d/frozen" "${flags[@]}" --vocoder checkpoint "${opts[@]}"
  else
   mkdir -p $d/scored/isolated-words
   python -u -m experiments.evaluation.willows_score "$src" "$d/frozen" "$d/scored" "${flags[@]}" --whisper-model local/whisper-align/small-en --harmonics --gaps --accents --mel-breakdown >$d/score.log 2>&1
  fi
 done
done
python -m experiments.evaluation.reader_comparison "$r"
CUDA_VISIBLE_DEVICES='' python -m experiments.evaluation.reader_modern "$r"
cp "$r/anchor/neural.pt" local/cori-speech/neural/neural-fast.pt
~~~
