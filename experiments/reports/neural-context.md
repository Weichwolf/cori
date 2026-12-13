# Context-sensitive pronunciation

The selected CLI checkpoint adds a grammatical role predictor to
[Duet](neural-melody.md). The original acoustic weights, timing and breathing
models are unchanged. For 17 ambiguous spellings the reader can now choose
a different UK phone sequence at each occurrence, including repeated words
in one sentence. Try the following.

```bash
./cori.py neural "I read your email yesterday. I'll read it again tonight." -o local/email.wav
./cori.py neural "She wound a clean bandage around the wound." -o local/bandage.wav
```

## Learning from transcripts

Only 26 training instances of “read” had either of the two dictionary
alignments. Instead of fitting a separate classifier for each word, learn
grammatical context from other words across 6,824 inventory passages.
Exclude the validation tracks and the historical chapter exclusions. Tag
the pretokenized passages offline using ufal.udpipe 1.4.0.1 and the
[English EWT model](https://github.com/jwijffels/udpipe.models.ud.2.5/blob/master/inst/udpipe-ud-2.5-191206/english-ewt-ud-2.5-191206.udpipe)
in local/cori-speech/hard20/english.udpipe. Its SHA-256 is
`784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957`.
Playback requires neither the tagger nor its library.

Reserve inventory tracks ending in 3 for model selection. Remove all 17
ambiguous words as prediction targets and skip common auxiliaries and
some function words. Use 57,753 training and 4,450 selection examples.
A shared GRU reads up to ten tokens per side, always toward the masked
word. Predict noun, modifier, base or non-third-person present, third-person
present, or past including participles. Token IDs cover 2,734 frequent forms
plus padding and unknown. Randomly hide 8% of visible context tokens during
training. Use 512 examples per update, AdamW, cosine decay from .005 to
.0002 and cross entropy on the tagger labels. Select by loss every 200 steps.

| Width | Seed | Loss at 200 | Selected step | Selected loss | Agreement with tagger |
|---|---:|---:|---:|---:|---:|
| 32 | 329 | .6781 | 800 | .5956 | 77.57% |
| 32 | 330 | .6770 | 800 | .5940 | 77.84% |
| 64 | 329 | .6234 | 400 | .5963 | 77.96% |
| 64 | 330 | .6240 | 400 | .5936 | 77.60% |

Each 1,200-step fit took about 2.2 seconds on the RTX 3060 after tagging.
The rebuilt ensemble matched all four weight sets exactly. Average class
probabilities from all four models, adding 609,556 parameters. During playback
limit context to the sentence so the next sentence is unnecessary for streaming.
Explicit grammatical cues handle auxiliaries, common prepositions and habitual
readings. The alternative phone sequences and these cues are hand specified.
Texts without these words bypass the predictor.

## Playback checks

Count intended phone choices separately from listening. These are targeted
development examples with labels chosen by the author. The first set informed
the cues. Freeze the model before the second screen. A subsequent distinction
between infinitive “to wound” and past-tense “wound” was motivated by validation
text. Both screens retained their scores after that change.

| Text set | Passages | Targets | Duet | Context |
|---|---:|---:|---:|---:|
| modern-context | 25 | 48 | 24 | 48 |
| modern-context-check | 20 | 32 | 17 | 28 |

Four misses remain in the second set. “Close both shutters” needs the voiced
verb ending. “Live broadcast” needs the long diphthong. “I read ... each week”
was intended as a present habit but permits a past reading. “Does anybody else
object?” needs the verb. The sample sizes and constructed pairs preclude an
overall error rate for arbitrary prose.

In active-level matched anonymous pairs I heard the intended distinction in
email, news, interview, family, clock, bandage and minute. “Present” improved,
while “record” had a subtler difference and still needed clearer stress.
The earlier “I read the number twice” now has the intended short vowel.
The CPU and streaming email samples both switched vowels correctly, with
a longer pause between the two sentences in streaming. No obvious clicks,
word loops or abrupt changes in voice identity.

Six validation clauses contain these words. Freeze both renders before
opening the original. Each q file plays original, Duet and Context with
matched active levels. In q2 and q3 the first vowel of “to record” improved
but the original has stronger final stress and a more open sound. The reader
kept the appropriate vowels in “shall I read” and “to wound” in q4 and q5.
Cori's breath after “man” remains missing. The 32 chapter-six readings
contain only “to live” and “to read”, both already correct. Compared with
Duet, 31 WAVs matched exactly. In 0094 one sample differed by one PCM unit.
No broad acoustic improvement is inferred.

Streaming the second set produced 79.92 s in 8.10 s including cold startup.
First PCM arrived after 2.91 s with stdin open. The warm median first block
was 39.8 ms after sentence availability. Peak block versus whole-sentence
difference was 3.48 PCM units. The pipe and per-sentence lengths matched.

## Reproduction

After [building Duet](../../docs/control-lab.md), use fresh local folders for each run.

```bash
. local/env.sh
w=local/cori-speech
python -m training.fit.context_trials "$w/context" --listen
cp "$w/context/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.reading_trials "$w/context/attention.pt" "$w/test-context"
for set in context context-check; do
  for m in duet context; do
    python -m experiments.evaluation.modern_readings "$w/$set-$m" attention --models "$w/$m" --prompts "experiments/protocols/modern-$set.json"
  done
done
python -m experiments.evaluation.listening_pairs "$w"/context-{duet,context}/attention "$w/context-pairs" --seed 10950540760790228570
python -m experiments.evaluation.listening_pairs "$w"/context-check-{duet,context}/attention "$w/context-check-pairs" --seed 15670515803620579898
python -m experiments.evaluation.stream_trials "$w/context-stream" --prompts experiments/protocols/modern-context-check.json
```
