# Pauses after short sentence openings

Keep the existing reader. A contextual correction improves gap timing in
The Secret Agent but does not transfer to The Scarlet Letter. The largest
audible omissions survive both training passes.

## Inventory and training

Take the first comma after one to four words in a complete sentence or
group of punctuation-bounded clauses from the [word contour corpus](neural-word-pitch-contours.md).
Use all eligible six-book inventory clips, excluding development chapters.
For the correction heads reserve tracks with remainder 3 modulo 5 for
selection and 2 for a final check. The parent may have seen inventory
chapters in all three folds. Measure the gap between speech phones at
10 ms resolution, including any breath.

On the 1,819 training cases from 75 chapters, the original seed 853
anchor predicts 54 gaps below 100 ms for recorded gaps of at least
200 ms, and 158 errors in the opposite direction. For one-word openings
alone the counts are 30 and 35. After “and” (36 examples) the mean
prediction is 86 ms versus 156 ms recorded. After “but” (22) it is
49 versus 137 ms. A uniform slowdown would also lengthen extra pauses.

Local uses the frozen 33-bin cumulative pause distribution, opening
length, quotation state on both sides, a switch flag and first words
seen at least six times. Context adds the parent's 916 lexical and
contextual features. Use a SiLU layer of width 24 or 48 respectively,
25% dropout and a zero-initialized output. Add up to ±180 ms to the
parent median, with a zero floor. Keep other marks unchanged.

Fit AdamW at .002 with 128 examples per update. Use smooth L1 in units
of 100 ms with beta .3 plus .35 times a softplus penalty for crossing
the opposite 100/200 ms threshold, smoothed over 35 ms. Select each seed
by validation MAE plus 200 ms times the fraction of threshold errors.
Average the selected logits before the bounded correction. Twelve fits
of 500 steps each took .74–.91 s per fit on an RTX 3060 after preparation.

The first pass used transcript quotation marks. Only 95 fitting examples
had either side marked as dialogue. The historical four-book normalization
lost typographic marks. In a second pass recover them from the source
books using the existing dialogue alignment. This raises quote coverage
to 734 fitting, 148 selection and 192 check examples. All other cached
tensors matched exactly. The two added books retain their transcript marks.

| Selection cost in ms, mean across seeds | 25 | 75 | 150 | 300 | 500 | Selected steps 1091/1092/1093 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Local | 103.5 | 104.1 | 103.7 | 103.3 | 103.6 | 25/150/300 |
| Context | 105.2 | 105.6 | 108.7 | 113.7 | 118.0 | 25/25/75 |
| Local restored | 103.5 | 103.9 | 103.7 | 104.0 | 103.9 | 25/500/25 |
| Context restored | 105.2 | 105.5 | 108.2 | 113.7 | 118.4 | 25/25/75 |

| Model | Selection MAE (465 from 24 tracks) | Check MAE (602 from 28 tracks) | Missed / extra |
| --- | ---: | ---: | ---: |
| Parent | 86.65 | 92.52 | 14 / 47 |
| Local | 85.43 | 92.07 | 14 / 44 |
| Context | 87.22 | 94.49 | 15 / 41 |
| Local restored | 85.76 | 92.06 | 14 / 41 |
| Context restored | 87.35 | 94.37 | 15 / 41 |

## Held readings

Reserve new paragraphs by printed text before scoring each comparison.
Exclude previously listed paragraphs even across split tracks of the
same chapter. Prefer multiple short openings. Freeze streamed controls,
gains and PCM from text and verify the manifests. Check that speech frame
counts and all unrelated pause lengths agree. The first two panels compare
parent, local and context. The two replication panels compare parent,
local and local with recovered quotes. Only three new eligible paragraphs
were available in the selected Seacole sections. The additional dialogue
panel requires at least one opening touching quoted speech per paragraph.

| Panel | Aligned / reserved | Openings | Gap MAE (ms) | Quiet run MAE (ms) | Missed / extra by model |
| --- | ---: | ---: | --- | --- | --- |
| Scarlet Letter | 11/11 | 17 | 72.5 / 68.4 / 73.8 | 96.5 / 94.1 / 94.1 | 1/0 each |
| Secret Agent | 17/18 | 37 | 106.4 / 104.2 / 96.6 | 114.1 / 111.9 / 104.3 | 0/3 each |
| Seacole | 3/3 | 3 | 202.5 / 202.5 / 198.7 | 200 / 193.3 / 193.3 | 0/1 each |
| Scarlet Letter dialogue | 11/14 | 16 | 119.1 / 117.1 / 117.6 | 133.8 / 128.8 / 133.8 | 1/2, 1/2, 2/2 |

The locator missed endpoints in 513-000 and 622-031 and lacked coverage
in 610-018 and 622-019. Quiet runs use 20 ms frames 30 dB below the peak
within 450 ms of the gap. This can include adjacent quiet consonants.
Resampling paired passages 10,000 times gives a context change of
−10.5 ms [−16.9, −3.9] in Secret Agent and +5.7 [−1.9, +13.2] in Scarlet
Letter. In the fresh dialogue comparison the restored change is −1.1
[−11.1, +8.4]. These small panels share chapters. Over 244 dialogue
words median pitch error remains 191–194 cents on 1,586 shared points.
The recording's median passage pitch span is 916 cents against 556
synthetic. Pitch tracking errors may contribute.

## Listening

I heard level-matched recordings and syntheses near the largest timing
errors. In 626-014 Cori holds “Ha” apart from “tempter” (400 ms).
The parent gives 12 ms and both fits zero. In 610-023 I prefer the
slightly shorter pause after “the governor is coming”. In 513-077 the
narrator flows straight through “there was a silence”. The synthetic
break remains conspicuous. The opposite happens before the separated
adjectives in 511-086 and 511-127. The originals draw each word out.
The extra gap in 719-018 follows printed “latter”, read as “later” by
Cori. In 607-032 “No, not thine” needs a dramatic pause. The recording
has 540 ms, the parent 46 and both local variants 35. On 618-032 all
three miss the sudden change in intensity around “answered her mother”.

I shuffled the three versions per prompt and matched RMS for four new
CPU prompts about a train, a meeting, a call and a sent message. I then
heard three fresh quoted prompts beginning “Wait”, “Oh” and “In that
case” with the restored fit. No consistent preference. “Oh” sounds rushed
and the reporting phrase in “No, she said quietly” stays detached. No
clicks or loops stood out. With warm assets on one CPU thread, local
and context each rendered about 13 s in 2.45–2.49 s. Restored produced
8.12 s in 1.64 s. No listener pairs were queued.

## Reproduction

Use the local alignment environment and cached locators from earlier
panels or supply the local Whisper dependencies for missing tracks.
Render all books first when repeating the complete experiment.

~~~bash
set -eu
. local/env.sh
r=local/opening-pauses
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.opening_pauses prepare "$p" "$r/data.pt" --transcript-quotes
python -m experiments.neural.opening_pauses fit "$p" "$r/data.pt" "$r/fit"
python -m experiments.neural.opening_pauses prepare "$p" "$r/restored.pt"
python -m experiments.neural.opening_pauses fit "$p" "$r/restored.pt" "$r/refit"
for stage in freeze score; do
  for name in scarlet secret seacole dialogue; do
    case "$name" in
      scarlet|dialogue) book=scarlet-letter-v2; edition=scarlet-letter ;;
      secret) book=secret-agent-v2; edition=secret-agent ;;
      seacole) book=seacole; edition=seacole ;;
    esac
    protocol=$edition-opening-pauses
    third=(--model context "$r/fit/context.pt")
    if [[ $name == dialogue || $name == seacole ]]; then
      third=(--model restored "$r/refit/local.pt")
    fi
    if [[ $name == dialogue ]]; then protocol=scarlet-letter-opening-dialogue; fi
    src=local/cori-speech/catalog-92/sources/$book
    opts=(--edition "$edition" --protocol "experiments/protocols/$protocol.json")
    if [[ $stage == freeze ]]; then
      python -m experiments.evaluation.willows_panel "$src/book.txt" "$r/$name-frozen" "${opts[@]}" \
        --model parent "$p" --model local "$r/fit/local.pt" "${third[@]}"
    else
      python -m experiments.evaluation.willows_score "$src" "$r/$name-frozen" "$r/$name-scored" \
        "${opts[@]}" --harmonics --whisper-model local/whisper-align/small-en
      python -m experiments.evaluation.opening_pauses "$r/$name-frozen" "$r/$name-scored"
    fi
  done
done
~~~
