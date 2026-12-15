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
