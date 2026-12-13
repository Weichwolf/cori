# Direct speech and reporting clauses

Select the existing [Sentence Mark](neural-punctuation.md) network for
pauses between a quoted question or exclamation and a reporting clause.
Keep the existing pitch model. The experimental dialogue networks below
did not consistently improve expression.

## Selected change

The neural reader already predicts gap distributions for six punctuation
marks. Until this experiment playback used its estimates only for commas.
A question followed by “he asked” often sounds disconnected when the gap
is as long as a transition between sentences. Count aligned inventory
gaps before a pronoun and a reporting verb using the list in
reading_dialogue.attribution. For this audit, the words alone identify
likely attributions. Quotation marks were stripped from much of the
training text.

| Preceding mark | Reporting clause | Other text | Median gap before reporting / other |
|---|---:|---:|---:|
| Question | 36 | 247 | 385 / 780 ms |
| Exclamation | 25 | 420 | 380 / 410 ms |

At playback require a transition from inside to outside double quotes,
a question or exclamation and a matching pronoun and verb. The frozen
network predicts each gap from the text. No fixed gap is imposed.
Streaming carries quote state between chunks and can wait for the next
two words after a closing quote, bounded by a newline or 32 characters.
A reporting clause on a separate input line can still be read separately.
Single quotes, names before the verb and nested quotations remain limitations.

On tracks 5, 110, 211 and 326 only six aligned cases met the lexical
condition. Five came from one track. Reconstruct adjacent clauses with
explicit quotes and compare predicted pause frames to the alignment.
Mean absolute error fell from 245.8 to 140.0 ms. Both exclamations got
slightly worse. This small diagnostic uses the input clock before audio
rendering. No chapter-six script triggers the selected change.

I listened to two sets of twelve new, active-level matched pairs with
randomized order. The first set had seven preferences for the new gap,
four for the parent and one tie (seed 2514424060461428641). The second
had nine, two and one (8452437235689647890). “What happens next?” and
“Would you like some tea?” now connect more naturally to “she asked”.
“Why?” sounded better with the old pause. Some exclamations still lack
urgency. These results reflect one listener. No obvious clicks or loops.
The selected CLI reproduced all twelve first-set candidate WAVs sample
for sample. CPU playback of “Can I help you?” and streaming of the
second set were clear. On the RTX 3060 the pipe produced 38.23 s in
7.57 s, including 4.36 s to first output. Warm median first block took
102 ms, real-time factor 0.072, maximum block difference 1.49 PCM units.

## Dialogue pitch and timing screen

The historical ASCII conversion removed typographic double quotes.
Recover their positions from the four local books, matching inventory
clips in source order. Propagate quote state across clip cuts. Keep the
same aligned words even where historical normalization merged tokens.
A word receives the state at its start. Straight double quotes toggle
the state, curly marks explicitly open or close. Quoted material can
include letters and titles as well as speech. Preserve all chapter exclusions.

Use the [sentence pitch](neural-sentence-pitch.md) features and frozen
ensemble offsets. Add a quote flag per word. Train on 3,614 complete
or clause-bounded sequences containing 48,562 quoted words. Backpropagate
only on quoted words, with unquoted neighbors available as context. Hold
out 67 sequences containing 684 quoted words. Use smooth L1 on half-word
log pitch and twice smooth L1 on log duration ratio. Add an absolute
penalty on the difference in within-sequence standard deviation for
at least six jointly voiced halves. Apply bounded corrections to log
duration and each half-word pitch. Preserve unquoted words.

Compare a 48-unit projection (40,803 parameters), two dilated convolutions
at width 64 (79,107) and three at width 128 (256,643). AdamW at 0.0008,
gradient norm limit one, 0.25 projection dropout, batches of up to 192
length-bucketed sequences. Twenty 12-epoch fits took 1.04–1.66 s each
on cached features with up to 631 MiB allocated. Select among trained
epochs 1, 2, 4, 8 and 12 by mean seed pitch MAE plus half the spread
error, a quarter of adjacent pitch jump error and duration MAE. Compare
the selected ensemble with the unchanged reader separately.

| Mode | Spread weight | Seeds | Epoch | Pitch cents | Spread error cents | Predicted SD cents | Jump error cents | Duration ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Unquoted parent | — | — | — | 157.83 | 63.84 | 210.48 | 159.87 | 32.39 |
| Quoted parent | — | — | — | 190.96 | 58.48 | 212.95 | 158.87 | 34.38 |
| Word | 0 | 459–460 | 1 | 188.63 | 63.47 | 202.05 | 155.05 | 33.70 |
| Local | 0 | 459–460 | 2 | 188.02 | 66.56 | 194.33 | 154.66 | 34.28 |
| Range | 1 | 459–460 | 2 | 188.98 | 61.04 | 207.11 | 155.65 | 34.08 |
| Wide | 1 | 459–460 | 1 | 189.02 | 60.42 | 208.12 | 155.68 | 34.18 |
| Arc | 2.5 | 459–460 | 1 | 190.21 | 58.19 | 214.10 | 159.81 | 33.69 |
| Bold | 4 | 459–460 | 2 | 190.10 | 58.55 | 214.35 | 160.38 | 34.07 |
| Range | 1 | 461–462 | 2 | 189.02 | 61.12 | 206.69 | 155.26 | 33.59 |
| Wide | 1 | 461–462 | 1 | 189.20 | 60.46 | 208.15 | 155.88 | 33.63 |
| Arc | 2.5 | 461–462 | 1 | 189.74 | 58.65 | 212.77 | 158.83 | 33.77 |
| Bold | 4 | 461–462 | 2 | 189.46 | 59.02 | 212.83 | 159.13 | 34.09 |

Recorded spread was 244.92 cents in quoted text and 251.81 in unquoted
text. Arc seed 459 gave 190.22, 189.80, 189.52, 193.56 and 195.32 cents
pitch error across the five checks. Deterioration after epoch four and
a weak listening result argue against longer runs. The diagnostic uses
continuous timing and half-word pitch before smoothing and playback.
Jump measures the change between consecutive words within the same
quote class. It excludes transitions between narration and dialogue.

## Listening and rendered evaluation

On ten dialogue pairs Arc won six, lost three and tied one (shuffle seed
3513144092185593510). Wide won three, lost six and tied one
(14138693473113311018). The two additional narrative controls were
identical for both. Arc with new seeds on twelve further dialogues won
two, lost seven and tied three (7930841447128346811). I heard a clearer
contrast between Tuesday and Thursday but little sense of whispering
in the warning about the baby. The CPU stream kept the two sentences
of the address quotation intelligible.

Restore quote flags for only the 32 development transcripts. Freeze
all WAVs for each reader before opening reference audio. Only 0028
and 0064 contained quoted words, 39 total. Arc preserved all other
WAVs exactly. Wide differed elsewhere by one PCM unit in one sample.
All three readers had 5.18 dB median mel distance and 20 ms median
word duration error on 859 words. Pitch medians were 95.67 cents for
the parent and 94.89 for both candidates with about 89% voiced coverage.
In 0028 Arc worsened pitch from 119.44 to 133.24 cents. In 0064 it
improved from 121.97 to 113.07 cents. Listening to original-first triples,
both models missed the breath after “yourself” and the dismissive change
in voice on “sad trash” (Arc seed 14676789033202857317, Wide seed
13764627149036573375). These comparisons cannot establish generalization.

## Rebuild

Use the [lab setup](../../docs/control-lab.md) and fresh output folders. The original
runs reused the frozen word summaries from the [peak screen](neural-peaks.md)
and cached BERT features. The commands below regenerate them. The historical
cache predates minor pronunciation fixes, so regenerated scores can vary.

```bash
w=local/cori-speech
python -m experiments.neural.attribution_trials "$w/attribution"
cp "$w/attribution/attention.pt" "$w/neural/neural.pt"
for n in punctS/selected attribution
do
  python -m experiments.evaluation.modern_readings "local/attrib/${n##*/}" attention --models "$w/$n" --prompts experiments/protocols/modern-attribution.json
  python -m experiments.evaluation.modern_readings "local/attrib2/${n##*/}" attention --models "$w/$n" --prompts experiments/protocols/modern-attribution-extra.json
done
python -m experiments.evaluation.listening_pairs local/attrib/{selected,attribution}/attention local/tag-a --seed 2514424060461428641
python -m experiments.evaluation.listening_pairs local/attrib2/{selected,attribution}/attention local/tag-b --seed 8452437235689647890
python -m experiments.evaluation.stream_trials local/attrib-stream --prompts experiments/protocols/modern-attribution-extra.json
python -m training.fit.dialogue_trials "$w/dialogue"
python -m training.fit.dialogue_trials "$w/dialogueC" --seeds 461 462 --modes wide range arc bold
python -m experiments.neural.dialogue_scripts local/dialogue-scripts
for n in base arc wide
do
  m="$w/dialogue/$n"
  if [[ "$n" == base ]]; then m="$w/punctS/selected"; fi
  python -m experiments.evaluation.modern_readings "local/dialogue-modern/$n" attention --models "$m" --prompts experiments/protocols/modern-dialogue.json --pitch-transfer
  python -m experiments.evaluation.reading_trials "$m/attention.pt" "$w/test-dlg$n" --scripts local/dialogue-scripts
done
python -m experiments.evaluation.reading_alignment "$w/dialogue-read" "$MFA_ROOT_DIR/pretrained_models" "$w"/test-dlg{base,arc,wide}
python -m experiments.neural.colour_playback local/dlg-book-arc "$w"/test-dlg{base,arc} --seed 14676789033202857317
python -m experiments.neural.colour_playback local/dlg-book-wide "$w"/test-dlg{base,wide} --seed 13764627149036573375
python -m experiments.evaluation.listening_pairs local/dialogue-modern/{base,arc}/attention local/arc-a --seed 3513144092185593510
python -m experiments.evaluation.listening_pairs local/dialogue-modern/{base,wide}/attention local/wide-a --seed 14138693473113311018
python -m experiments.evaluation.modern_readings local/dlg-extra/base attention --models "$w/punctS/selected" --prompts experiments/protocols/modern-dialogue-extra.json
python -m experiments.evaluation.modern_readings local/dlg-extra/arc attention --models "$w/dialogueC/arc" --prompts experiments/protocols/modern-dialogue-extra.json
python -m experiments.evaluation.listening_pairs local/dlg-extra/{base,arc}/attention local/arc-b --seed 7930841447128346811
```
