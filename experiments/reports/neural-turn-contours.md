# Word pitch within quoted turns

Start from the [seven-book mixed inventory](neural-restored-turns.md).
Keep the original cached word clock and checked labels. For each mixed
sentence split words into uninterrupted stretches of narration or speech.
Require three words with at least one half supported by two or more voiced
points in both prediction and target. In the fitting fold, after the
Seven offset, the squared mean residual accounts for 40.3% of mean squared
pitch error in direct speech and 28.0% in reporting. These ratios give
each stretch equal weight. The remaining variation includes tracking and
alignment error as well as intonation.

## Fit

Remove the mean half-word residual within a stretch for the loss. Predict
a scalar per word and subtract its mean weighted by supported predicted
halves. This keeps the predicted register fixed on the input clock.
Smoothing, the vocoder and measured voicing can still change it in audio.
Fit one hidden SiLU layer with dropout .2 and bounded tanh output.
Use AdamW at .003 with seeds 1401–1403. The small model sees role,
position, length, duration, existing accent, relative pitch and support.
Lexical adds word and clause features. Semantic adds the contextual
embeddings and remaining pitch inputs. All runs used the RTX 3060.

Use the same chapter splits as Seven, 1,443 fitting stretches, 199 for
selection and 435 for checking. Mean selection MAE in cents at each step
across the three seeds follows. Baseline is 143.42. Select separately
by seed and average the resulting predictions.

| Features | Width | 10 | 25 | 50 | 100 | 200 | 400 | Check overall / reporting / speech |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Seven | | | | | | | | 152.47 / 141.45 / 163.86 |
| Local |16|142.78|141.44|141.11|141.09|141.07|141.16|150.49 / 138.91 / 162.46|
| Lexical |32|142.40|141.37|141.77|142.02|142.83|144.21|150.44 / 138.38 / 162.89|
| Semantic |48|141.11|141.01|142.07|143.32|145.11|147.17|149.38 / 135.68 / 163.52|

Local selected steps 100/50/100. All other fits chose 25. Local and
Semantic led on selection and were taken to playback.

## Frozen playback

At 093f06b lock 21 previously unused mixed paragraphs in existing
development chapters. Order by switch count then text hash. Freeze
all 105 readings with the same frontend and continuous quote timing
before opening reference audio. One Scarlet Letter paragraph failed
text coverage. The 20 usable paragraphs contain 337 words and 2,077
shared pitch points. For contour error compare word median Praat
pitch after subtracting the mean over words within each stretch.
Require three words supported by two or more pitch points in every
reading including the reference. Average absolute errors by stretch.

| Reader | Median mel dB | Median pitch cents | Centered reporting (18) | Centered speech (20) |
|---|---:|---:|---:|---:|
| HiFi-GAN quote timing |5.997|189.9|215.95|204.60|
| Vocos Anchor |5.801|180.3|195.21|192.74|
| Seven |5.797|176.2|195.09|198.30|
| Local |5.801|171.1|181.41|205.93|
| Semantic |5.794|169.0|171.46|201.83|

All duration medians are 24.4 ms. The new variants reduce reporting
errors. Both worsen centered speech relative to Anchor and Seven.
Keep the variants experimental. The small, chapter-dependent panel and
pitch tracking errors make differences uncertain.

I heard level-matched excerpts at the largest improvements, regressions
and remaining errors in pitch jumps. In 825-041 the lively rise into
“I believe” was missing. In 823-024 “came back the answer” sounded
too forceful. The apparent 924-cent jump for Seven at “agreed Ruth”
in 823-015 was not convincing by ear and may reflect octave tracking.
In 513-032 “I thought so” gained lift with Local. The plea “Don't ask
me” in 513-070 lacked the high, strained quality of the original.
In 619-009 the brighter “now I can stretch” helped. In 613-008
Dimmesdale sounded like “Dim-is-dale”. In 615-015 the readers rushed
past “answered Hester Prynne” into the next quotation without Cori's
breath or pause. Narration still resembles Cori more than characters.
I heard no clear clicks or loops. In a separate shuffled CPU comparison
on “Wait for me” the carry version sounded slightly higher. I had no
consistent preference between the two decoders.

## Reproduction

Use the prepared [Seven data and controls](neural-restored-turns.md),
[installed readers](../../docs/readers.md), development books and local
alignment environment. The original scoring reused isolated chapter
word locations. Run from the repository root in a fresh output folder.

~~~bash
set -eu
. local/env.sh
r=local/turn-contours
python -m experiments.neural.turn_contours local/restored-turns "$r"
python - <<'PY'
import torch
from pathlib import Path
r=Path('local/turn-contours')
base=torch.load('local/cori-speech/neural/vocos-anchor.pt',weights_only=True,map_location='cpu')
for key,path in [('seven',Path('local/restored-turns/seven/cue.pt')),('local',r/'local.pt'),('semantic',r/'semantic.pt')]:
 s=torch.load(path,weights_only=True,map_location='cpu')
 torch.testing.assert_close(s['net'],base['net'],rtol=0,atol=0)
 base['word_accents']['turn_register']=s['word_accents']['turn_register']
 torch.save(base,r/(key+'-reader.pt'))
PY
for stage in freeze score; do
for edition in moving-pictures secret-agent scarlet-letter; do
 b=$edition-v2
 if [[ $edition == moving-pictures ]]; then b=$edition; fi
 src=local/cori-speech/catalog-92/sources/$b
 opts=(--edition "$edition" --protocol "experiments/protocols/$edition-turn-contours.json")
 frozen=$r/$edition-frozen
 out=$r/$edition-scored
 if [[ $stage == freeze ]]; then
 python -u -m experiments.evaluation.willows_panel "$src/book.txt" "$frozen" "${opts[@]}" --vocoder checkpoint --model hifi local/cori-speech/neural/hifigan-quote-timing.pt --model fast local/cori-speech/neural/vocos-anchor.pt --model seven "$r/seven-reader.pt" --model local "$r/local-reader.pt" --model semantic "$r/semantic-reader.pt"
 else
 mkdir -p "$out/isolated-words"
 cp local/restored-turns/$edition-scored/isolated-words/*.json "$out/isolated-words/"
 python -u -m experiments.evaluation.willows_score "$src" "$frozen" "$out" "${opts[@]}" --harmonics --whisper-model local/whisper-align/small-en --mel-breakdown --accents > "$r/$edition.log" 2>&1
 python -m experiments.evaluation.turn_register "$frozen" "$out"
 fi
done
done
python -m experiments.evaluation.turn_contours "$r"
~~~
