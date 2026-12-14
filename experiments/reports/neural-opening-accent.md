# Timing and pitch at an early content word

Keep the reader unchanged. The small head reduces within-word pitch movement
error in The Scarlet Letter. It does not replicate in The Secret Agent.
Neither head gives a clear listening improvement.

## Inventory

Reuse the text-only controls and aligned pitch labels of the six-book
[word contour study](neural-word-pitch-contours.md) with the same .35
seed 853 Vocos anchor. Check the parent digest, inventory manifests,
chapter assignments, cached rows and word clocks. Use the first word
outside the lexical function groups or an explicit contrast (not, never,
only, no) within four words. This is a proxy for emphasis. It misses
expressive function words and can select unstressed words such as “there”.
An opening can be the start of a complete sentence or a group of clauses.
Skip units shorter than four words or without a match. Of 7,890 units,
6,402 from 122 inventory tracks supply fitting targets and 1,139 from
nine disjoint tracks supply internal selection.

Measure duration on aligned speech frames and pitch on each voiced half
with at least two frames in both readings. Approximate the parent's
contribution by adding its unsmoothed word offset to both predicted
halves. On internal openings the parent averages 2.55 ms short, 31.98
cents high and falls 54.51 cents more than the recording across halves.
These signed biases hide substantial local errors.

Compare one SiLU layer of width 32 on local text, clock, predicted pitch
and position features with width 64 including the frozen contextual
embedding. Width and context are confounded. The outputs are bounded
changes in log duration (±.22), pitch level (±125 cents) and opposing
offsets for the two halves (±66 cents each). At playback blend pitch
around the voiced midpoint and smooth over five frames. Round the
new word budget to whole frames and redistribute it among its phones.
All unselected phone counts and silence durations stay fixed.

Use AdamW at .001, batch 128, dropout .2 and smooth L1 on errors scaled
by 50 ms, 140 cents and 100 cents respectively. Weight movement by .4
and squared output by .1. Select the lowest mean ratio to parent MAE
across the three outputs and average selected predictions across seeds.
Each 600-step fit took 1.53–1.69 s on the RTX 3060 after preparation.

| Internal movement MAE in cents | 25 | 75 | 150 | 300 | 600 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local 1081 | 168.8 | 165.3 | 164.1 | 161.5 | 159.5 | 600 |
| Local 1082 | 168.0 | 165.1 | 163.4 | 161.1 | 159.4 | 600 |
| Context 1081 | 165.4 | 163.5 | 160.5 | 158.2 | 158.6 | 300 |
| Context 1082 | 165.3 | 163.9 | 161.1 | 157.7 | 158.9 | 150 |

| Internal MAE | Duration (ms) | Half pitch (cents) | Movement (cents) |
| --- | ---: | ---: | ---: |
| Parent | 46.76 | 207.81 | 173.80 |
| Local | 46.49 | 200.44 | 159.47 |
| Context | 46.73 | 200.98 | 159.11 |

## Reserved playback

Freeze all three streamed readers on both existing nine-passage panels
before scoring. Verify manifests and word sequences. Reanalyze the WAVs
with Praat every 10 ms, sampling at frame centres. Use the printed
alignment for recordings and text-derived word boundaries for synthesis.
Local changed 40 opening durations and context changed 42 out of 103.
All other word lengths and pause frame counts matched.

| Opening MAE | Parent | Local | Context |
| --- | ---: | ---: | ---: |
| Scarlet Letter, 59 durations (ms) | 48.65 | 48.65 | 48.77 |
| 118 pitch halves (cents) | 214.98 | 207.41 | 214.19 |
| 59 movements (cents) | 192.06 | 172.61 | 183.34 |
| Secret Agent, 44 durations (ms) | 57.93 | 57.41 | 58.19 |
| 88 pitch halves (cents) | 158.99 | 148.33 | 151.05 |
| 44 movements (cents) | 132.56 | 133.96 | 126.68 |

With 10,000 paired passage bootstrap draws, mean movement error changes
by −18.45 cents [−30.64, −7.49] and +2.23 [−13.19, +19.38] for local.
Context changes it by −6.98 [−21.69, +6.20] and −4.41 [−14.98, +4.98].
All corresponding pitch and duration change intervals include zero.
The 90 ms reference “there” in 601-048 has a suspicious octave jump
and accounts for a large absolute error. Raising the pitch floor from
85 to 120 Hz as a sensitivity check leaves 58 and 44 movements. The
local changes are then −23.64 and +1.20 cents.

Across all 1,503 Scarlet Letter words and 808 Secret Agent words,
parent/local/context median Mel errors are 5.454/5.463/5.463 and
5.415/5.428/5.412 dB. Median absolute F0 errors on 9,538 and 5,043
common positions are 106.57/106.24/106.24 and 84.47/84.47/84.47 cents.
Median duration errors are 22.97/22.88/23.04 and 21.44/21.32/21.27 ms.
Strong HNR errors remain around 3.4 and 3.7 dB on 3,495/3,823 and
1,879/2,028 strong reference positions.

## Listening

I heard active-level matched excerpts from the reference, parent and
local model. “Nevertheless” (601-048) and “suddenly” (514-202) have
smaller measured errors. Both generated readings still hurry through
“But” into “nevertheless” and sound more airy than the original.
I heard no octave leap on “there”. On “object” (513-003), I also heard
context. The narrator separates the following sentence more clearly
than any of the three versions. “Mrs” in that paragraph still lacks the
soft lead into a much more forceful “who always”. In 601-008 the
narrator breaks and breathes after an emphatic “Why”. Both syntheses run
through it. The chosen word “degenerate” comes too late to address that.

I listened to three new CPU readings per model in shuffled order at
matched RMS. “Not yet” stays detached from “she said”, “Olivia” rises
and falls slightly differently, and “Never share the code with anyone”
still sounds evenly paced. No clear preference or obvious clicks or loops.
Local and context produced about 12.3 s in 2.29 and 2.30 s on one
CPU thread with warm assets. No user comparisons were queued.

## Reproduction

Use the earlier word contour caches and aligned panels.

~~~bash
set -eu
. local/env.sh
r=local/opening-accent
p=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
mkdir -p "$r"
python -m experiments.neural.opening_accent prepare "$p" local/word-pitch-contours "$r/data.pt"
python -m experiments.neural.opening_accent fit "$p" "$r/data.pt" "$r/fit"
models=(--model parent "$p")
models+=(--model local "$r/fit/local.pt" --model context "$r/fit/context.pt")
for stage in freeze score; do
 for entry in "scarlet scarlet-letter-v2 scarlet-letter scarlet-letter-sentence-level local/sentence-level-continuity/reference" "secret secret-agent-v2 secret-agent secret-agent-vits-warm-timing local/vits-warm-timing/secret-reference"; do
    read -r name book edition protocol ref <<< "$entry"
    source=local/cori-speech/catalog-92/sources/$book
    options=(--edition "$edition" --protocol "experiments/protocols/$protocol.json")
    if [ "$stage" = freeze ]; then
        python -u -m experiments.evaluation.willows_panel "$source/book.txt" "$r/$name-frozen" "${options[@]}" "${models[@]}"
    else
        python -u -m experiments.evaluation.willows_score "$source" "$r/$name-frozen" "$r/$name-scored" "${options[@]}" --harmonics --movement --aligned-reference "$ref"
    fi
 done
done
python -m experiments.evaluation.opening_accent "$p" "$r/scarlet-frozen" local/sentence-level-continuity/reference
python -m experiments.evaluation.opening_accent "$p" "$r/secret-frozen" local/vits-warm-timing/secret-reference
~~~
