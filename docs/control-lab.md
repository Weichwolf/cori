# Cori neural speech lab

The immediate goal is natural British English narration in one voice.
[Issue 6](https://github.com/Weichwolf/cori/issues/6) tracks direct neural TTS.
Hardware, MIDI and further work on deterministic sources are deferred.

A later German voice candidate is [Ramona Deininger-Schnabel](https://librivox.org/reader/6507),
LibriVox reader 6507. Her solo German recording of [Sterben](https://librivox.org/sterben-by-arthur-schnitzler/)
is a starting point for a future corpus audit.

See the [dialogue experiments](neural-narration.md) for the latest context and level comparisons.
The [corpus pitch study](neural-corpus-pitch.md) compares adaptation and range calibration on two reserved audiobook sections.
The [word pitch label study](neural-word-labels.md) compares ordinary and checked vowel pitch on the same words.
The [book sampling study](neural-book-balance.md) tests word pitch transfer on a separate audiobook.
The [spectral clock study](neural-spectral-clock.md) compares locally matched spectral envelopes and training through Vocos.
The [Vocos projection study](neural-vocos-harmonics.md) compares waveform training with and without harmonic supervision.
The [vowel envelope study](neural-vowel-envelope.md) tests spectral transport losses on matched vowels.
The [repeated clause study](neural-parallel.md) also checks sensitivity to pitch tracking settings.
The [confidence experiment](neural-reliability.md) compares training losses on the full sentence inventory.
The [pitch response experiment](neural-response.md) measures transfer through the acoustic model and vocoder.
The [word prosody study](neural-oracle.md) separates training reconstruction from text-only prediction.
The [hierarchy experiment](neural-hierarchy.md) tests clause register and feedback from predicted pitch.
The [coordination study](neural-coordination.md) compares joint and independent timing, pitch and level prediction.
The [phrase pace study](neural-phrase-pace.md) measures rounded durations across the larger inventory.
The [sentence pause study](neural-turns.md) measures dialogue and narration gaps in full and streamed playback.
The [sentence onset study](neural-sentence-resets.md) compares joint timing, pitch and intensity in complete and streamed readings.
The [trajectory study](neural-mixture.md) compares one, three and six possible pitch contours per sentence.
The [rhythm study](neural-rhythm.md) tests joint pitch and duration and calibrates the metrics on repeated readings.
The [passage history study](neural-history.md) measures how changing earlier clauses affects the same words.
The [discrete contour study](neural-codes.md) separates acoustic reconstruction from text prediction.
The [pitch motion study](neural-shape.md) tests clause register, pitch peaks and movement on a fixed clock.
The [comma timing study](neural-joins.md) evaluates the speech and silence on both sides of a printed comma.
The [short aside study](neural-asides.md) tests joint timing across two commas and the words between them.
The [connected speech study](neural-link.md) tests discrete linkage, acoustic supervision and missing final consonants.
The [acoustic representation study](neural-codec.md) compares mel, continuous and quantized residual prediction with reconstruction.
The [predicted timing study](neural-retime.md) compares aligned and free phone clocks, voiced phase and waveform supervision.
The [blind replication](neural-repeat.md) checks longer passages, identical controls, reversals and harmonicity.
The [delivery study](neural-delivery.md) compares shared and separate predictors of dialogue prosody and pause energy.
The [acoustic grouping study](neural-modes.md) tests reporting verbs on chapter folds and new dialogue.
The [inflection study](neural-inflection.md) tests word accents, whispered speech and the upper pitch limit.
The [upper register study](neural-upper.md) extends decoded pitch beyond 400 Hz and checks spontaneous use.
The previous [comma experiment](comma-context.md) belongs to the historical system.

## Rebuild

Use the [private corpus setup](handoff.md), Python 3.13, NumPy, SciPy,
PyTorch 2.11 with CUDA and praat-parselmouth 0.4.7. Provide the UK pronunciation
dictionary at local/cori-speech/hard20/pronunciation.dict or pass --dictionary
to the CLI. The historical sample bank is unnecessary. Install espeak-ng on
PATH for unfamiliar words. Keep model files and audio in ignored local/.
For [context training](neural-context.md), install ufal.udpipe 1.4.0.1
and place the English EWT tagger at
local/cori-speech/hard20/english.udpipe. The CLI runs without that tagger.
For Joint 8 training and playback, also install safetensors and prepare
the [two BERT files](neural-semantics.md#local-setup) locally.
The [selected sentence pitch model](neural-sentence-pitch.md) also requires the [stress dictionary](neural-segments.md#setup).
Each training command creates a fresh output directory. Use a new name for reruns.

The acoustic network learns only from Cori. The frozen
[SpeechBrain LJSpeech HiFi-GAN](https://huggingface.co/speechbrain/tts-hifigan-ljspeech)
is an external Apache-2.0 neural vocoder trained on another reader.
Its hash is checked before loading tensors. The 22,050 Hz input uses
80 Slaney mel bands, FFT length 1024, hop 256 and natural log amplitude.
A six-second inventory reconstruction of 01-0000 preserved the pitch,
breath and timbre well by ear. This tests only the vocoder.

```sh
w=local/cori-speech
s=sounds/speech
mkdir -p "$w/hifigan"
curl -fL https://huggingface.co/speechbrain/tts-hifigan-ljspeech/resolve/17fbdc3aae35b81e1554111fa54eab5f2b70cedb/generator.ckpt -o "$w/hifigan/generator.ckpt"
python "$s/control_data.py" "$w/four-books" "$w/control-all"
python "$s/control_clause.py" "$w/four-books" "$w/control-all" "$w/clause-units.json"
python "$s/reading_data.py" "$w/four-books" "$w/clause-units.json" "$w/mel22"
for seed in 320 321; do
  python "$s/reading_net.py" "$w" "$w/readnet-$seed" --seed "$seed" --steps 1500
done
python "$s/reading_net.py" "$w" "$w/binned" --steps 3500 --arch attention --pitch-bins
python "$s/reading_net.py" "$w" "$w/contour" --seed 321 --steps 3000 --arch attention --pitch-bins --contour --warm "$w/binned/attention.pt"
mkdir -p "$w/neural"
python "$s/reading_gaps.py" "$w/four-books" "$w/contour/attention.pt" "$w/gap-comma" --seed 321
python "$s/reading_pronunciation.py" "$w" "$w/gap-comma/attention.pt" "$w/diction"
python "$s/reading_air.py" "$w" "$w/diction/attention.pt"
python "$s/reading_inhale.py" "$w" "$w/air322/attention.pt"
python "$s/reading_pronunciation.py" "$w" "$w/long322/attention.pt" "$w/air-glides" --glides
for seed in 322 323; do
    python "$s/reading_net.py" "$w" "$w/phrase$seed" --seed "$seed" --steps 2400 \
        --pitch-bins --arch attention --contour --phrase --warm "$w/gap-comma/attention.pt"
done
python "$s/reading_melody.py" "$w/duet" "$w/air-glides/attention.pt" \
    "$w/phrase322/attention.pt" "$w/phrase323/attention.pt"
python tools/context_trials.py "$w/context" --listen
python tools/vowel_trials.py "$w/side"
python tools/form_trials.py "$w/side/selected/attention.pt" "$w/forms2"
python tools/contour_trials.py "$w/forms2/learned/attention.pt" "$w/bands"
python tools/semantic_trials.py "$w/bands/balance348/attention.pt" "$w/semantics"
python tools/segment_trials.py "$w/semantics/joint8/attention.pt" "$w/seg-long" \
    --modes wide --seeds 364 365 366 367 --epochs 40
python tools/contrast_trials.py "$w/contrast"
python tools/sentence_pitch.py "$w/arcs2" --modes expressive --seeds 413 414 415 416
python tools/breath_trials.py "$w/breathsB" --modes wide --seeds 419 420 421 422
python tools/punctuation_trials.py "$w/punctS" --sentence --modes mark --seeds 425 426 427 428
python tools/attribution_trials.py "$w/attribution"
python tools/inventory_joins.py "$w/joins" "$MFA_ROOT_DIR/pretrained_models"
python tools/joined_inventory.py "$w/joins" "$w/dash-joins" --breaks
python tools/relative_levels.py local/relative-train --freeze
python tools/relative_trials.py local/relative-train "$w/relative"
python tools/paragraph_trials.py "$w/paragraph"
python tools/unmarked_layout.py "$w/layout"
python tools/cadence_data.py local/cadence-train
python tools/cadence_trials.py local/cadence-train "$w/cadence-joint"
python tools/inverted_trials.py local/relative-train "$w/inverted"
cp "$w/inverted/attention.pt" "$w/neural/neural.pt"
```

Exclude all chapters in corpus_split.EXCLUDED, including development chapter
six. The four books supplied 6,488 inventory clips. One failed preparation.
Keep usable portions of clips with unknown phones. Require lexical agreement
with aligned words and reject units containing an unlabelled phone or lacking
terminal punctuation. The first unit of a clipped excerpt may lack its left
context. Splitting relies on punctuation and may mishandle abbreviations.
The 21,723 retained units from 6,035 clips include 400 questions. Tracks 5,
110, 211 and 326 supply 687 validation units. The other 21,036 are available
for fitting. Buckets round to 32 frames. Loss excludes padding. Validation
uses 12 fixed sampled batches, with reference durations and predicted prosody.
Run independent text-only checks before promoting a model.

## Neural architecture and experiments

Each word receives lexical flags for its neighbours, clause position,
boundary marks and contrast cues. Each phone sees two phones on either side
and word onsets. A duration head predicts log duration. An expanded frame
sequence passes through residual convolutions and optional self-attention.
Auxiliary heads estimate log pitch, voicing and energy. Each training clause has
a 50 percent chance of using target prosody. Inference
always predicts these values. A second convolution stack emits mel spectra.
This borrows the separation of variance predictors from
[FastSpeech 2](https://arxiv.org/abs/2006.04558). The implementation is a
small custom model. The [HiFi-GAN](https://arxiv.org/abs/2010.05646) decoder
produces speech without recorded units, MIDI or an analytic oscillator.

The validation loss combines log-mel L1, temporal difference L1, duration
Huber, voiced pitch L1, voicing cross entropy and energy L1 with weights
1, 0.35, 0.6, 0.2, 0.15 and 0.25. The contour experiment adds penalties for
total duration and within-clause pitch spread during training. A warm start
loads model weights and begins a new optimizer schedule. It is not an exact
optimizer resume. Seeds are recorded, GPU results can vary.

| Trial | Trainable parameters | Steps | Validation log-mel L1 | Decision |
| --- | ---: | ---: | ---: | --- |
| Local context | 2,138,132 | 1,500 | 0.7233 / 0.7252 | Retain as ablation |
| With attention | 2,286,356 | 1,500 | 0.7172 / 0.7225 | Small advantage on two seeds |
| Attention and 64 soft pitch bins | 2,298,644 | 3,500 | 0.6878 | Evaluate longer training separately from the change in conditioning |
| Contour warm start | 2,298,644 | 2,750 selected of 3,000 more | 0.6772 | Selected for neural CLI |

These are natural-log training diagnostics. They cannot be compared to the
5 dB word-aligned development target. The pitch-bin experiment also used
more steps. The first two 1,500-step runs took about 22–24 seconds each
on an RTX 3060, excluding data preparation. Training peak allocated memory
was about 1.6 GiB. The external vocoder adds about 14 million frozen parameters.

## Evaluation

```sh
python cori.py --list
python cori.py attention "Did it open on your phone?" --models "$w/binned" -o local/phone.wav
python tools/modern_readings.py "$w/new-binned" attention --models "$w/binned"
python tools/reading_trials.py "$w/binned/attention.pt" "$w/test-binned"
python tools/reading_trials.py "$w/contour/attention.pt" "$w/test-contour"
python -m unittest discover -s sounds/speech
python tools/check_reference.py
```

The modern suite checks ten full texts against normalized inventory transcripts.
It is a development set with no target recordings. The chapter-six trial
requires the 32 historical development transcripts and originals under
hard20-wide, or an equivalent directory via --texts. It renders all texts
before reading any evaluation audio. No test timing enters synthesis.
Pitch range is P90 minus P10 of voiced frames in cents, summarized across passages.
Duration ratios compare whole clips, including pauses. The independent books
and regression excerpts remain sealed in these experiments.

| Median across 32 | F0 Hz | P90–P10 cents | Duration ratio |
| --- | ---: | ---: | ---: |
| Cori | 215.0 | 743 | 1.000 |
| Attention at 1,500 | 207.3 | 470 | 0.894 |
| Pitch bins at 3,500 | 212.2 | 502 | 0.928 |
| Contour warm start | 216.0 | 572 | 0.985 |

The contour run used 51 more seconds and 1,575 MiB peak. The extra steps
and changed loss are confounded. The phone question still lacks lift and
there is an exaggerated pause between sentences. The reading of 0080
still misses the breath. Phrasing improved in 0046. Playback of the new
video-call sentence matched the saved trial WAV byte for byte on this host.
A pronunciation correction maps “said” to /sɛd/ after hearing “sighed” in
0064. The old alignment dictionary contains /sajd/ and remains unchanged.
For unseen phones the CLI maps UK fallback IPA to supported units.

The binned voice says “And when very young” more smoothly than the small
waveform decoders. It still sounds breathy. In 0055 “pleasure” and “childhood”
lose emphasis. In 0080 the narrator takes a breath after “eyes” and the
generated voice runs through. On new texts, the phone question needs a clearer
intonation change. “Not the whole meeting” lacks contrast. No listening
qualification yet. The CLI also supports [sentence streaming](neural-stream.md).
Blind listening and fresh prose outside development remain open.

See [word-level results and pause selection](neural-timing.md) and
[phrase context and pronunciation](neural-phrase.md) for the current
CLI checkpoint and remaining acoustic deficits. See [separate timing and
unprinted pauses](neural-breaks.md) for the next two comparisons. The current
default adds [neural pause decoding](neural-air.md), [breathing and restored
glides](neural-inhale.md) and [independent pitch prediction](neural-melody.md) to Diction.
The current CLI also adds [context-sensitive pronunciation](neural-context.md).
The [waveform loss experiments](neural-colour.md) improved spectral agreement
without a clear listening preference. The selected checkpoint adds a
[localized vowel correction](neural-detail.md) and
[contextual function words](neural-forms.md) to Context. It calibrates
[pitch movement at four time scales](neural-contour.md).
The [generator adaptation trials](neural-vocoder.md) tune the final HiFi-GAN layers and measure spectral movement.
The [reconstruction compensation study](neural-vocoder-reconstruction.md) compares mel and multi-resolution losses through the frozen generator.
The [pitch reset experiments](neural-resets.md) show why the pitch encoders retain full context.
The selected reader adds [contextual pause prediction](neural-semantics.md).
The [word timing and pitch experiments](neural-prominence.md) compare contextual duration corrections.
The CLI now uses [contextual phone durations](neural-segments.md) with Joint 8.
The earlier [word boundary models](neural-boundaries.md) learn where to pause and for how long without punctuation.
The [question contour comparison](neural-questions.md) retains Duet.
See [stressed vowel measurements](neural-accents.md) for accent training and playback.
The [predicted duration runs](neural-predicted-clock.md) test separate phrase and vowel corrections.
The [vowel dynamics and flow experiments](neural-dynamics.md) retain [Sentence Mark](neural-punctuation.md).
The [pitch-conditioned flow trials](neural-pitch-flow.md) test pitch transfer, longer fits and noun pronunciation.
The [sentence peak comparison](neural-peaks.md) measures peak placement with full sentence context.
The [joint vowel trials](neural-nuclei.md) test timing and pitch at stressed nuclei.
The [level trials](neural-levels.md) compare phrase dynamics and waveform feedback.
The [junction trials](neural-junctions.md) add pitch, level and pause activity targets to sentence punctuation.
The [dialogue trials](neural-dialogue.md) select contextual pauses before reporting clauses.
The [paragraph timing model](neural-paragraphs.md) uses blank lines and adjacent clause lengths.
See [sentence phrasing and headings](neural-phrasing.md) for the 16 GPU fits and the selected blank-line timing.
The [cadence experiment](neural-cadence.md) adjusts pitch and level just before a predicted pause.
The [expression trials](neural-reactions.md) compare sentence pitch curves and select quieter verb-first reporting phrases.
The [style trials](neural-style.md) compare learned style codes with direct prediction and repair dental fricatives.
The [phonation trials](neural-phonation.md) compare spectral and waveform changes for whispered speech.
The [source balance trials](neural-source.md) measure harmonic energy and identify a pronunciation error in Reuben.
The [reporting voice model](neural-relative.md) learns how far to lower the voice after direct speech.
The [quotation boundary trials](neural-transitions.md) repair lost separators and compare pitch and timing changes at switches.

## Earlier screening runs

The first 0.96-second pilot used four deterministic instruments with separate
controllers and one neural waveform decoder. The waveform pilot is retained
as a comparison only. Overlapping 16-sample neural blocks and temporal
convolutions were subsequently trained on the complete clauses. A pitch clock
conditions these neural generators. They learn the output samples directly.

```sh
python "$s/control_net.py" "$w/control-all" "$w/screen" --clauses "$w/clause-units.json" --steps 750 --kinds frames conv frames-wide conv-wide
for seed in 320 321; do
  python "$s/control_net.py" "$w/control-all" "$w/neural-$seed" --clauses "$w/clause-units.json" --steps 1000 --kinds frames conv --pitch-head --seed "$seed"
done
```

The small decoders have about 634k parameters, the wide versions 1.25M.
At 750 steps the narrow convolutional decoder's pitch collapsed. Its spectral
score alone looked deceptively good. Supervised pitch gradients recovered
the range. At 1,000 steps the convolutional model achieved multiresolution
log-power errors of 1.2465 and 1.2422 versus 1.2753 and 1.2724 for the frame
model. Both buzzed on the phone question. Widening nearly doubled the runtime
with little audible benefit at 750 steps. These losses differ from acoustic
model losses. Avoid multihour training without a reproducible validation trend
and audible progress on fresh text.

For historical source comparisons, train control_net.py without --clauses
using --kinds pulse minimum glottal wavetable --steps 6000. Then run
control_probe.py with the prepared data and model directory. On common
inventory validation windows the four spectral losses were 1.2393, 1.2383,
1.2248 and 1.4334. Free optimization of controls for 250 iterations on a
different training-only batch reduced the glottal loss from 1.2131 to 0.3136.
Such an inversion is diagnostic only. Wavetable pitch collapsed and the voice
was audibly distorted. All four replayed 0046 and 0064 byte for byte on CPU
from --controls bundles using control_synth.py without a text model.
