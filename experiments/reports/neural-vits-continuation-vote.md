# Single-listener VITS continuation protocol

## Exploratory evidence

The six mixed comparisons on 15 December 2026 were a screen. Epoch 36
won over full-1042 on the letter, epoch 12 over 36 on the morning and
full-1042 over 12 on the stairs. Only the last choice had a thumbs-up.
The wide epoch 21 won over standard epoch 36 on the shore. At matched
epoch 21 the window comparison yielded one tie and one double rejection.
The listener identified an apparent voice change between the question
and the rest of the evening dialogue. Exclude all six from inference.

## Fixed comparison before voting

Test the effect of the full seven-book 36-epoch continuation against
the starting reader full-1042 on [72 new prompts](../protocols/vits-continuation-72.json).
Use the original 24,576-sample window run. Do not select checkpoints
based on interim votes. Fix both voices at length scale 1.18, zero
sampling noise, 400 ms sentence gaps and separate Piper sentence synthesis.
No post-processing other than the listening page's active level matching.
Freeze text, ONNX and configuration hashes and all WAVs before queueing.
Shuffle prompt order and independently randomize A and B for each prompt.

The primary outcome is preference for epoch 36 among decisive votes.
A thumbs-up counts as a single win. Report ties and double rejections
separately with denominator 72. Never replace a tied or rejected case.
Collect exactly one judgement per text. Only analyse after the fixed
72 responses. No interim tests or subgroup claims. If there are no
decisive responses the preference is undefined.

Use a two-sided exact binomial test of equal choice probability at
alpha 0.05 and a 95% Clopper-Pearson interval. With 60 decisive votes,
39 wins in either direction pass the two-sided threshold. Power for a
true 70% preference in independent decisive choices is about 84% at 60
and 56% for a 65% preference. Actual power depends on abstentions.
These are model-based estimates. The prompts were deliberately written
to cover six categories and one listener can have correlated responses
or fatigue. Limit interpretation to this listener and material.
A non-significant result does not establish equivalent quality.

Run the stages in order from the repository root in the Piper environment.

```sh
python -m experiments.evaluation.vits_continuation_vote freeze
python -m experiments.evaluation.vits_continuation_vote enqueue
python -m experiments.evaluation.vits_continuation_vote score
```

## Results on 15 December 2026

All 72 pairs received one vote. The 144 served WAVs matched the
level-matched renders. Of 65 decisive choices, 36 favoured epoch 36 and
29 favoured full-1042. The continuation share was 55.4% (exact 95%
interval 42.5–67.7%, two-sided p = 0.457). Seven pairs (9.7%) were
rejected together and none tied. Six of the continuation wins and two
of the baseline wins received a thumbs-up. These are included in the totals.

The comparison establishes neither a clear preference nor equivalence.
Keep full-1042 as the listening reference and retain the completed
24,576-sample epoch 36 as a candidate. Its playback model is
`local/vits-long/onnx/epoch-36.onnx` (63,516,051 bytes plus 5,871 bytes
of JSON). The resumable checkpoint is 845,888,150 bytes. The separate
32,768-sample run branched after epoch 12 and was absent from this panel.

### Descriptive counts for follow-up

| Prompt group | full-1042 | Epoch 36 | Both rejected |
| --- | ---: | ---: | ---: |
| Narration | 5 | 7 | 0 |
| Dialogue | 6 | 5 | 1 |
| Questions with attribution | 7 | 3 | 2 |
| Sentence transitions | 4 | 7 | 1 |
| Longer sentences | 5 | 6 | 1 |
| Expressive prose | 2 | 8 | 2 |

Each row contains twelve examples. Use the patterns to choose diagnostic
tasks only. In particular, test whether the continuation retains its
expressiveness while maintaining a consistent voice across a question,
attribution and reply. The listener reported a voice change in the earlier
mixed trial 95. In both epoch 21 renders the median pitch went from about
250 Hz to 176 Hz to 230 Hz. The reference measured 213, 198 and 210 Hz.
These measurements describe the example and do not establish the cause.

Keep the rejected prompts as regression cases. They were expressive-02,
expressive-11, question-00, question-02, dialogue-05, long-09 and
continuity-05. In question-00 (trial 115), the shared British phonemizer
produced /laɪvz/ for the verb in “My sister lives there”, where /lɪvz/
is expected. This is a confirmed pronunciation error. The listener did
not attribute each rejection to a specific cause. Check the frontend
separately from acoustic training and evaluate any changes on fresh texts.
