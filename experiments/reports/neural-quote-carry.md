# Carrying a predicted speaking register through direct speech

The [seven-book reader](neural-restored-turns.md) predicts a pitch
offset for each turn of mixed sentences. A quoted sentence after “she
said” loses the cue. Test retaining the last quoted offset in a scalar
per stream. Apply it to uninterrupted quoted sentences, clear it on
narration, a paragraph boundary or the end of the continuation, and
replace it on another mixed sentence. This assumes immediate resumption
after a reporting phrase in the same paragraph. It can assign the wrong
speaker. No training or reference features enter this comparison.
The opt-in checkpoint uses the existing paragraph and quotation tracking.

## Reserved readings

Select previously unused paragraphs containing mixed speech followed
by a fully quoted sentence of at least two words. Lock 40 paragraphs
in three published texts at 2c462dc before testing. Freeze both readings
of all paragraphs before locating references. The development chapters
have been used in earlier studies. Seven passages failed location or
coverage and three more had mismatched word alignments.

Compare the median voiced Praat pitch of the last quoted span in the
mixed sentence and the first fully quoted sentence after it. Skip the
reporting words. Use absolute errors in cents of the second pitch and
of the signed difference between the two pitches. Average by passage.
All tables give Seven then Carry.

| Book | Passages | Second pitch MAE | Jump MAE | Median word log-mel dB | Median F0 error cents | Median duration error ms |
|---|---:|---|---|---|---|---:|
| Moving Picture Girls |18|245.5 / 191.4|162.9 / 164.6|5.893 / 5.875|194.1 / 187.3|28.98|
| Secret Agent |4|379.8 / 335.2|127.4 / 149.4|5.688 / 5.753|216.7 / 216.7|26.18|
| Scarlet Letter |8|251.9 / 212.9|53.8 / 73.6|5.779 / 5.786|167.0 / 162.8|30.98|

Pooled second pitch MAE fell from 265.1 to 216.3 cents (20/30
improved, change −48.8, 95% passage bootstrap interval −87.4 to −10.1).
Jump MAE rose from 129.1 to 138.3 (12/30 improved, change +9.2,
interval −29.4 to +46.7). Median absolute pitch movement fell from
78.2 to 70.2 cents against 120.8 in the recordings. The 10,000 draws
ignore dependence between passages from the same chapter.

## Listening

I listened at matched levels around the greatest jump error reductions,
increases and worst remaining errors per book. The reference comparisons
were open.

* Alice sounds more animated after the switchboard in 823-017, still
  slower than the original. “He's a good boy” (825-005) starts late
  and the downward change is too small. Neither “And now for Oak Farm!”
  (825-063) has the original upward emphasis.
* In 619-033 the lifted “But do not stray far” helps but misses the
  stress on “not”. In 617-022 the second “It was I” sounds closer in
  brightness despite a worse jump. The extra pause before “not less
  than he” and the weak personal pronouns lose Hester's urgency.
* In 513-061 the higher “He came just like this” sounds more like
  the original. Breath and repeated statements are too evenly spaced.
  In 515-042 the light “Here” is less convincing than the original
  low, abrupt delivery. The narrator resembles Cori more consistently
  than the characters do. I heard no clear clicks or looping.

In shuffled CPU playback, “Call the caretaker” sounded more connected
in the higher version after “My keys are still inside,” she said.
After “he said” the difference was hard to hear. The brighter reading
of “Keep walking,” her mother whispered. “Do not turn around. We are
nearly home.” sustained the voice better but sounded high and fully
voiced. Both preferred readings were Carry when unmasked. One blind
user pair on this last case is pending. A paragraph break and a return
to narration produced identical PCM across arms on two further prompts.
Five prompts totalled 24.89 s of output in 6.09 / 4.58 s on one CPU
thread in fixed order, including warm-up. Keep the default unchanged.

## Pause diagnosis

Every aligned gap before the continuation is 778 ms in both arms
against a median of 605 ms in the recordings. It is longer in 24/30 cases including
18/18 in Moving Picture Girls. The streaming period floor of 780 ms
rounds to 67 frames. The aligned gaps include any breath.

Separately inspect only fitting tracks (exclude remainders 2 and 3).
Require complete clause coverage, contiguous frame and phone indices,
a period and no paragraph break. Measure intervening silence labels on
the 10 ms inventory clock. Group by quotation flags before and after
the boundary. The next word suffices for this diagnostic. Truncated
clips and selection of within-clip pairs may favour short gaps.

| Book | Mixed to quoted, n / median ms | Quoted to quoted | To narration |
|---|---|---|---|
| Moving Picture Girls |59 / 560|239 / 480|89 / 760|
| Secret Agent |24 / 700|169 / 620|171 / 1000|
| Seacole |2 / 605|10 / 480|111 / 1060|

Next test contextual period timing from inventory with paragraph resets,
including a control for changes to the surrounding speech.

## Reproduction

Use the previous Seven model and catalogue alignment environment.
The scoring run reused cached isolated word locations from the last
panel. They can also be generated after freezing.

```bash
. local/env.sh
r=local/quote-carry
mkdir -p "$r"
p=local/restored-turns/seven/cue.pt
src=local/cori-speech/catalog-92/sources
python - <<'PY'
import torch
s = torch.load('local/restored-turns/seven/cue.pt', weights_only=True, map_location='cpu')
s['word_accents']['turn_register']['carry'] = True
torch.save(s, 'local/quote-carry/carry.pt')
PY
for stage in freeze score; do
  for e in moving-pictures secret-agent scarlet-letter; do
    b=$e-v2
    if [[ $e == moving-pictures ]]; then b=$e; fi
    opts=(--edition "$e" --protocol "experiments/protocols/$e-quote-carry.json")
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/$b/book.txt" "$r/$e-frozen" "${opts[@]}" \
        --model seven "$p" --model carry "$r/carry.pt" || exit 1
    else
      python -m experiments.evaluation.willows_score "$src/$b" "$r/$e-frozen" "$r/$e-scored" \
        "${opts[@]}" --harmonics --whisper-model local/whisper-align/small-en
    fi
  done
done
python -m experiments.evaluation.quote_carry "$r"
python -m experiments.neural.quote_gaps "$src"
```
