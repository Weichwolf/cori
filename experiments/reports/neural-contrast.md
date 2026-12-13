# Initial rounding and final nasals

The selected reader extends [Long with dictionary corrections](neural-segments.md).
The training inventory contains 84 instances of quite aligned to /k aj t/
and no kite. Collapsing secondary lip rounding in the training labels
lets the network infer a glide from the following /t/. At inference quite
already has an explicit /w/. Kite has none but still sounded like quite.

## GPU pilot

Use the same localized objective and optimizer as the side experiment.
Freeze Long and fit 128 offsets to the vowel embedding in the four
positions of a five-phone window where initial /k aj/ is visible.
Mark initial qu before this vowel as /w/ in training and validation so
those sequences do not trigger the correction. The loss emphasizes
the vowel and includes the log duration error. Of 21,036 intact training
clauses, 113 matched. Only three of 687 validation clauses matched.
These include no independent test of transfer to kite.

| Seed | Held mel L1 at 0 / 100 / 200 / 300 steps | Held log duration MAE at 0 / 300 | GPU seconds |
|---|---|---|---:|
| 411 | .882 / .838 / .842 / .847 | .485 / .270 | 7.76 |
| 412 | .882 / .829 / .825 / .839 | .485 / .257 | 7.10 |

Peak GPU allocation was 1,587 MiB. Both fits still sounded rounded on
the solar panels prompt. Discard both. A longer run has little support.

## Selection

A context probe substituted /n l s # m d p k/ for the lookahead /t/
while encoding just the initial /k/ and /aj/. I heard the strongest
separation with /n/ and the silence symbol. Both won three of three
randomized, level-matched pairs against Long on kite, quite and kites
(seeds 9291347892110647069 and 2632752648364556041 respectively).
Select the silence symbol to hide the cue. This adds no silence frames.
The actual stop, timing networks and cross-word sequences are preserved.
This is a narrow intervention. Names and unfamiliar words may still fail.

In parallel, change dictionary-final /ɪ n/ to /ɪ ŋ/ in words spelled
with final ing, affecting 125 entries. I preferred the correction in
four of four pairs on thin, thing, nothing and everything (seed
8960501939536165247). The same correction is included in both context
variants. All judgments are by one listener using development prompts.

Freeze 32 generated WAVs for each reader before scoring against chapter
six. Joint alignment matched all 859 words. The nasal correction alone
gave 5.20 dB, 94.63 cents and 20 ms. In the final comparison both Long
and the combined reader gave 5.20 dB, 94.89 cents and 20 ms. Mean paired
mel change was +.0003 dB with interval [−.027, +.028]. The alignment
can move the last decimal between runs. Of 32 WAVs, 29 were byte
identical and 0033 differed by one PCM unit at one sample.

In original-first level-matched triples (seed 2598150142208375645),
I preferred the new kite and string in 0091 (−.29 dB) and slightly
preferred Long on nothing remained in 0087 (+.30 dB). The voice still
sounds smoother and less dynamic than Cori, especially on oak and
shattered. No obvious click or repeated phrase in these clips. The
narrow pronunciation gains warrant selection. Broad naturalness remains
open. The CPU reading retained the contrast. Streaming nine sentences
took 4.24 s to first output cold, 60 ms median warm, with warm real-time
factor .071 and peak block difference 1.62 PCM units or less.

## Reproduce

After the Long step in [the lab](../../docs/control-lab.md), run the following
in a fresh output location using the local environment.

```sh
w=local/cori-speech
python -m experiments.neural.contrast_trials "$w/contrast"
for n in seg-long/diction contrast/{nasals,plain411,plain412,masked,donor}; do
  python -m experiments.evaluation.modern_readings local/contrast-new/${n##*/} attention \
    --models "$w/$n" --prompts experiments/protocols/modern-contrast.json
done
python -m experiments.evaluation.listening_pairs local/contrast-new/{diction,masked}/attention \
  local/prom-blind-masked --seed 2632752648364556041
for n in nasals masked; do
  python -m experiments.evaluation.reading_trials "$w/contrast/$n/attention.pt" "$w/test-$n"
  python -m experiments.evaluation.reading_alignment "$w/align-$n" "$MFA_ROOT_DIR/pretrained_models" \
    "$w/test-seg-diction" "$w/test-$n"
  python -m experiments.evaluation.paired_readings "$w/align-$n" test-seg-diction
done
python -m experiments.neural.colour_playback local/contrast-book "$w"/test-{seg-diction,masked} \
  --seed 2598150142208375645
cp "$w/contrast/masked/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/contrast-stream --prompts experiments/protocols/modern-contrast.json
```
