# Phrase pace and predicted phone duration

The [small coordination pilot](neural-coordination.md) left almost all
word lengths unchanged. This experiment uses the larger inventory and
explicitly models the rounding that happens in playback.

## Method

Freeze the current Inverted reader through the contextual phone timing
networks on inventory text before loading the word duration targets.
Reassemble the punctuation-bounded units within each uninterrupted passage.
Remove silence from all duration sums and keep every predicted pause.
Insert the new correction after phone timing and before cadence, sentence
pitch and mel prediction. Later models see the new clock.

Each word has lexical, punctuation, position, phone count and stress cues.
The clock variant adds log total and mean durations, first, last, longest
and shortest phone durations, and the fractions occupied by vowels and
the primary stressed vowel. All inputs come from text. The network uses
64 channels with residual convolutions at dilations one and two. Phrase
pools a second output across the complete clause to predict an overall log
pace correction limited to ±0.15. It normalises local offsets by their
duration-weighted mean in linear time so they preserve the clause total
before clipping and rounding. Semantic adds frozen first-piece English
BERT features to the phrase model. Local log offsets are bounded by ±0.2
and combined offsets by ±0.3.

Round once per word, enforce at least two frames per phone and redistribute
the change proportionally across phones by largest remainder. Use the
rounded duration in the forward loss and the continuous derivative during
backpropagation. Optimise smooth L1 on word durations (beta two frames)
plus 0.25 times smooth L1 on clause errors divided by the square root
of the word count (beta four frames). Train with AdamW at 0.001, gradient
norm limit one, dropout 0.2, up to 384 clauses per batch and seeds
611 through 614. Select the best nonzero checkpoint by mean relative
development error in word duration, clause duration and changes in log
duration between adjacent words. Average over seeds for selection, then
average predicted log corrections before rounding for playback. The
uncorrected parent remains eligible as the default.

## Larger inventory

The 7,039 passages contain 21,036 training clauses with 146,703 words
and 493,867 predicted speech phones, plus 687 development clauses with
5,032 words. The following curves report mean single-model word MAE in ms.
The selected column uses the four-model ensemble. The unchanged baseline
was 32.53 ms per word and 115.40 ms per clause.

| Reader | Word MAE at epochs 0 / 1 / 2 / 4 / 8 / 12 | Epoch | Selected word / clause ms | Four fits, s | Peak MiB |
|---|---|---:|---:|---:|---:|
| Lexical | 32.53 / 33.00 / 32.89 / 32.80 / 32.98 / 33.01 | 4 | 32.81 / 116.94 | 11.82 | 162 |
| Clock | 32.53 / 33.04 / 32.86 / 32.88 / 32.89 / 33.14 | 2 | 32.84 / 116.62 | 11.46 | 159 |
| Phrase | 32.53 / 32.99 / 32.83 / 32.82 / 32.85 / 33.03 | 2 | 32.80 / 116.74 | 12.84 | 159 |
| Semantic | 32.53 / 32.97 / 32.95 / 32.91 / 33.24 / 33.21 | 4 | 32.85 / 116.66 | 13.49 | 1,038 |
| Fixed | 32.53 / 32.56 / 32.60 / 32.64 / 32.64 / 32.70 | 1 | 32.55 / 115.40 | 14.59 | 159 |

Times on the RTX 3060 exclude preparation and contextual encoding.
A fresh process reproduced all four selected Phrase weight sets exactly.
The training words tended to be longer than predicted, while the baseline
already exceeded total development speech time by 0.59%. The first four
variants increased that excess to 0.95–1.30%.

Fixed is a follow-up control. Rescale each training clause's reference
durations to the predicted total, suppress the shared shift and redistribute
the existing frames. Independent rounding initially moved the clause error
to 115.52 ms. To enforce the original budget exactly, reserve two frames
per phone and allocate remaining frames to words by largest remainder,
both in the training forward pass and after ensemble averaging.

## Playback

Freeze text-only controls, gains and audio before scoring 64 multi-clause
development passages. Score Fixed separately on the same texts. All pauses
were verified identical across readers. Compare absolute errors in 1,869
word durations, 259 clause speech totals and 1,766 adjacent log duration
ratios within sentences. These timing estimates use the aligned speech
intervals and generated controls. Pitch and level use rendered waveforms.

| Reader | Word median / mean ms | Clause mean ms | Log ratio MAE | Changed words |
|---|---:|---:|---:|---:|
| Inverted | 20.68 / 30.43 | 101.10 | .19085 | — |
| Lexical | 20.68 / 30.49 | 101.47 | .19105 | 118 |
| Clock | 20.77 / 30.64 | 101.43 | .19123 | 226 |
| Phrase | 20.68 / 30.61 | 101.51 | .19103 | 173 |
| Semantic | 21.27 / 30.50 | 100.77 | .19098 | 359 |
| Fixed | 20.68 / 30.44 | 101.10 | .19087 | 72 |

The Semantic clause difference has a paired passage bootstrap interval
of −4.06 to +3.06 ms. Its waveform pitch MAE changed from 166.14 to
165.28 cents early and 158.98 to 157.98 late on common voiced halves.
Relative level error was 1.97 vs 1.96 dB. No convincing benefit.

## Listening and pauses

I listened to active-level matched pairs with randomised order for twelve
new prompts outside the four books. My initial choices in a–l order were
`--2-12-122-1` for Phrase and `-212-11-212-` for Semantic. After opening
the keys I found seven Phrase and four Semantic pairs with identical PCM.
Some had received preferences, a useful warning about single-listener
uncertainty. Among differing pairs Phrase had zero wins, two losses and
three ties. Semantic had two wins, four losses and two ties. The stairs
list never really accelerates. The whispered line stays in a fairly full
voice. I heard no distinct clicks or loops. Standalone CPU WAV playback
of the address prompt was clear, with little rhythmic emphasis on the
individual letters.

I compared level-matched originals, Inverted and Semantic directly.

- 211-0018-8, largest word improvement (47.61 to 45.15 ms). The consonants
  and vowel colour sound familiar but both readers rush past “this fiery
  chaos”. The aligned pause was 1,380 ms against 406 predicted.
- 326-0001-10, largest regression (46.09 to 49.96 ms). Both readers sound
  heavier and more segmented, with less lift on “clearer” and “nearer”.
- 211-0006-6, highest remaining error (73.62 ms). Cori sustains “huge
  black shapes”. Both renders insert conspicuous breaths around that group.
- 211-0031-8, largest gap error. The original leaves a long beat between
  “What hasn't?” and the return to narration. Both readers take a short
  breath and continue in a similar register (1,570 vs 418 ms).

Among 195 internal punctuation boundaries the mean absolute aligned
gap error was 121.72 ms. 77 exceeded 100 ms and 25 exceeded 250 ms.
Only 68 word errors exceeded 100 ms and none exceeded 250 ms.
Aligned gaps can contain breaths. The two largest misses lack explicit
paragraph breaks in the input. Six of ten question or exclamation
boundaries missed by over 250 ms, too few to justify a fixed adjustment.
Keep Inverted. Investigate longer discourse and dialogue context for
pauses and narrator resets, including streamed readings.

## Rebuild

Follow the [lab setup](../../docs/control-lab.md) through Inverted. Use a fresh folder.

```bash
p=local/pace2
w=local/cori-speech
mkdir "$p"
python -m experiments.neural.pace_data "$p/data.pt"
python -m training.fit.pace_trials "$p" "$p/data.pt"
python -m experiments.neural.cadence_data "$p/valid" --models "$w/inverted" "$p"/{lexical,clock,phrase,semantic}
python -m experiments.neural.pace_score "$p/valid" inverted lexical clock phrase semantic
python -m experiments.neural.cadence_data "$p/budget" --models "$w/inverted" "$p/fixed"
python -m experiments.neural.pace_score "$p/budget" inverted fixed
for m in "$w/inverted" "$p"/{phrase,semantic}; do
  python -m experiments.evaluation.modern_readings "$p/new/${m##*/}" attention --models "$m" --prompts experiments/protocols/modern-phrase-pace.json --corpus "$w/dash-joins/four-books/clips.json"
done
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,phrase}/attention "$p/ab-phrase" --seed 1135118741974531991
python -m experiments.evaluation.listening_pairs "$p/new/"{inverted,semantic}/attention "$p/ab-semantic" --seed 11808435353108570300
CUDA_VISIBLE_DEVICES='' ./cori.py attention 'He gave me the address very carefully, one letter at a time.' --models "$p/semantic" -o "$p/cpu.wav"
```
