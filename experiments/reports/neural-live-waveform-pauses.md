# Sentence pauses on streaming PCM

Apply the learned sentence durations from the [contextual pause study](neural-streamed-pauses.md)
to PCM from the [Vocos anchor .35 seed 853 reader](neural-vocos-band-anchor.md).
The earlier [offline editor](neural-waveform-pauses.md) needed two complete
renders. This version decodes the parent once. It applies the same
centre splice to internal sentence gaps and to gaps between text windows.

After a terminal mark, the stream emits up to six frames of trailing
silence and holds the remaining PCM for the next text window. It credits
the emitted frames towards the new gap duration. Explicit paragraph breaks
keep their original audio. At end of input, the stream emits the original
trailing silence. Centre edits use up to 10 ms of raised-cosine overlap
when shortening and fades to and from inserted silence when lengthening.
The spoken PCM and its annotations are copied on the original clock.

## Reserved readings

Before opening the references, select four paragraphs from each of
sections 12 and 15 of the pinned [Scarlet Letter text](../protocols/scarlet-letter-live-waveform-pauses.json).
Neither section was selected in the previous Scarlet Letter protocols.
Choose from paragraphs of 70–250 words with at least three sentence
marks, ranked by SHA-256 of `waveform-stream-v1:{section}:{index}`.
Freeze and hash both models' WAVs and controls from text. Replicate
on the earlier [Secret Agent panel](../protocols/secret-agent-vocos-band-anchor.json).

The Scarlet Letter score covers six passages and 960 words. The
locator missed an endpoint for `615-047`, and `615-044` failed the
exact reference word alignment check. Secret Agent scores six passages
and 524 words using the earlier alignment exclusions. These are
development readings and the two models use the same passages and words.

| Panel and metric | Parent | Live edit |
| --- | ---: | ---: |
| Scarlet Letter sentence gap MAE, 26 gaps, ms | 480.65 | 207.67 |
| Scarlet Letter acoustic quiet MAE, ms | 502.31 | 239.23 |
| Scarlet Letter median word mel error, dB | 5.616 | 5.616 |
| Scarlet Letter median F0 error, cents | 103.39 | 103.39 |
| Scarlet Letter median word duration error, ms | 24.20 | 24.20 |
| Secret Agent sentence gap MAE, 41 gaps, ms | 259.05 | 168.61 |
| Secret Agent acoustic quiet MAE, ms | 260.98 | 174.15 |
| Secret Agent median word mel error, dB | 5.549 | 5.549 |
| Secret Agent median F0 error, cents | 109.67 | 109.67 |
| Secret Agent median word duration error, ms | 23.01 | 23.01 |

Equal passage weighting yields gap MAE changes of −307 ms [−376, −236]
for Scarlet Letter and −151 ms [−243, −58] for Secret Agent.
The intervals are descriptive 10,000-draw paired passage bootstraps
with seed 612615. All six scored passages improve in Scarlet Letter and
five of six improve in Secret Agent. Speech PCM, gain and control rows
are byte-identical after excluding silence-labelled frames for all
1,839 rendered words, including the four passages that failed alignment.
Across two GPU renders of the Scarlet Letter panel one sample in
`612-017` differed by one PCM count in both readers. The frozen parent
and edited speech within each render matched exactly.

At word 67 in `612-004`, the gap grows from 778 to 1,358 ms against a
1,370 ms reference. At word 16 in `612-017`, the gap grows from 778 to
1,242 ms where Cori pauses for 210 ms. The silence label can include
breath and decay. On Secret Agent, the median absolute HNR error on
strongly voiced words rises from 3.470 to 3.595 dB when the analysis
windows can overlap the edited gap. The median mel and pitch errors
remain above the development targets.

## CPU playback and listening

On an i5-10400 with CUDA disabled, median cold first PCM over three runs
was 3.54 s for the parent and 3.58 s for the edited reader. The program
returned audio after the first complete sentence while stdin was still
open. The edited reader produced 34.47 s of audio in 19.57 s including
four process startups. The weather prompt sent in fragments produced the
same PCM as one text argument saved with `-o`. Standalone WAV output and live
playback use the same stream for the edited checkpoint.

Four newly written short readings exercise a question and its reporting
clause, several complete narrative sentences, a paragraph break and a
change from dialogue to narration. The 534,528 spoken samples match
exactly between both readers on CPU. The four prompts are available as a blind test.
Reference comparisons around the largest improvement and regression
were prepared locally. The audio input interface did not deliver a
listenable sample to the reviewer. Keep the pause model opt-in pending
audition.

## Reproduction

Create the candidate from the two earlier checkpoints and evaluate on
the pinned Scarlet Letter panel. The `willows_score` command verifies
the frozen manifest before it opens the audio.

```bash
. local/env.sh
r=local/live-waveform-pauses
p=experiments/protocols/scarlet-letter-live-waveform-pauses.json
b=local/cori-speech/catalog-92/sources/scarlet-letter-v2
parent=local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
turns=local/streamed-pauses/fit/mixed/neural.pt
mkdir -p "$r/models"
python - "$parent" "$turns" "$r/models/neural.pt" <<'PY'
import sys
import torch

parent, turns, output = sys.argv[1:]
state = torch.load(parent, weights_only=True, map_location="cpu")
timing = torch.load(turns, weights_only=True, map_location="cpu")
torch.save(dict(state, waveform_turns=timing["turns"]), output)
PY
python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/scarlet-frozen" \
    --edition scarlet-letter --protocol "$p" \
    --model parent "$parent" --model live "$r/models/neural.pt"
asr="$PWD/local/whisper-align"
libs="$PWD/.venv/lib/python3.13/site-packages/nvidia"
export LD_LIBRARY_PATH="$libs/cublas/lib:$libs/cudnn/lib:${LD_LIBRARY_PATH:-}"
PYTHONPATH="$asr/deps" python -m experiments.evaluation.willows_score \
    "$b" "$r/scarlet-frozen" "$r/scarlet-scored" \
    --edition scarlet-letter --protocol "$p" --gaps --harmonics \
    --whisper-model "$asr/small-en"

CUDA_VISIBLE_DEVICES='' python cori.py neural --models "$r/models" \
    "The rain stopped just before sunrise. No one went out at first."
```

For Secret Agent, use the same models and the Secret Agent protocol
above. Pass `--aligned-reference local/vocos-band-anchor/secret-scored`
to the scorer in place of `--whisper-model`.
