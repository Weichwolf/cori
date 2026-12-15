# Cori neural speech lab

The immediate goal is natural British English narration in one voice.
[Issue 6](https://github.com/Weichwolf/cori/issues/6) tracks direct neural TTS.
The retired experimental code, fixtures and results are available in the
[historical tree](https://github.com/Weichwolf/cori/tree/d39d0e8/experiments/archive).

A later German voice candidate is [Ramona Deininger-Schnabel](https://librivox.org/reader/6507),
LibriVox reader 6507. Her solo German recording of [Sterben](https://librivox.org/sterben-by-arthur-schnitzler/)
is a starting point for a future corpus audit.

The [seven-book VITS continuation](../experiments/reports/neural-vits-long.md) starts from the listener-selected full-1042 reader.
The [72-pair blind comparison](../experiments/reports/neural-vits-continuation-vote.md#results-on-15-december-2026) found no clear winner between full-1042 and epoch 36.

The [long Vocos run](../experiments/reports/neural-vocos-long.md) trains explicit prosody and acoustic features on seven books and includes text-free replay.

The [excitation study](../experiments/reports/neural-voiced-excitation.md) compares learned diffuse sound with changes to pitch, voicing and energy.

The [voice quality study](../experiments/reports/neural-voice-naturalness.md) separates decoder effects from acoustic prediction on matched inputs and tests spectral detail.

The [UK pronunciation checks](../experiments/reports/neural-reader-entries.md) cover stem vowels and medial r in both readers.

See [reproducible readers](readers.md) for the selected methods and [turn contours](../experiments/reports/neural-turn-contours.md) for the latest dialogue comparison.
See the [dialogue experiments](../experiments/reports/neural-narration.md) for the latest context and level comparisons.
The [corpus pitch study](../experiments/reports/neural-corpus-pitch.md) compares adaptation and range calibration on two reserved audiobook sections.
The [word pitch label study](../experiments/reports/neural-word-labels.md) compares ordinary and checked vowel pitch on the same words.
The [word pitch contour study](../experiments/reports/neural-word-pitch-contours.md) measures pitch changes within words on two reserved audiobook panels.
The [word surprisal study](../experiments/reports/neural-word-surprisal.md) compares contextual word predictability and frequency for pitch and timing.
The [book sampling study](../experiments/reports/neural-book-balance.md) tests word pitch transfer on a separate audiobook.
The [spectral clock study](../experiments/reports/neural-spectral-clock.md) compares locally matched spectral envelopes and training through Vocos.
The [Vocos projection study](../experiments/reports/neural-vocos-harmonics.md) compares waveform training with and without harmonic supervision.
The [Vocos backbone study](../experiments/reports/neural-vocos-backbone.md) compares late decoder blocks with tuning the Fourier projection alone.
The [Vocos input study](../experiments/reports/neural-vocos-inverted-mel.md) compares free Mel inversion and three learned input corrections.
The [word spectral calibration study](../experiments/reports/neural-word-spectral-calibration.md) compares smooth Vocos output corrections and separates average spectral error from its within-word variation.
The [VITS waveform coverage study](../experiments/reports/neural-vits-waveform-coverage.md) measures a longer end-to-end continuation and separates decoder reconstruction from text prediction.
The [VITS inventory scale study](../experiments/reports/neural-vits-full-inventory.md) compares fourfold inventory expansion at the same waveform training budget.
The [VITS inventory replication](../experiments/reports/neural-vits-inventory-replication.md) separates absolute pitch, register and within-word motion across two seeds.
The [VITS text-prior study](../experiments/reports/neural-vits-text-prior.md) compares latent and waveform supervision at fixed duration predictions.
The [VITS word-timing study](../experiments/reports/neural-vits-word-timing.md) compares uniform pacing with duration prediction fitted to audited words and gaps.
The [warm VITS timing study](../experiments/reports/neural-vits-warm-timing.md) adapts the trained predictor and tests whether retaining within-word phone timing helps at a slower pace.
The [sentence level study](../experiments/reports/neural-sentence-levels.md) compares bounded corrections against 131 recorded transitions.
The [live vowel check](../experiments/reports/neural-uk-vowels.md) repairs the pronunciation of unfamiliar words such as “expires”.
The [voiced spectrum study](../experiments/reports/neural-voiced-spectrum.md) tests whether reducing high-frequency bias improves voice quality.
The [ordinal playback check](../experiments/reports/neural-spoken-ordinals.md) compares numeric and spelled English ordinals.
The [dictionary tie audit](../experiments/reports/neural-reader-ties.md) checks 18 spoken forms against related words and British IPA.
The [opening accent study](../experiments/reports/neural-opening-accent.md) tests joint duration and pitch corrections on the first likely accent.
The [opening pause study](../experiments/reports/neural-opening-pauses.md) tests short comma pauses and restored dialogue marks.
The [dialogue range study](../experiments/reports/neural-dialogue-range.md) separates sentence pitch span from register and local accuracy.
The [turn register study](../experiments/reports/neural-turn-register.md) tests separate offsets for narration and direct speech within one sentence.
The [attribution comparison](../experiments/reports/neural-turn-attribution.md) tests whether reporting words help predict dialogue pitch.
The [Moving Picture Girls study](../experiments/reports/neural-picture-dialogue.md) tests dialogue transfer and restores quotation state at clip boundaries.
The [restored dialogue comparison](../experiments/reports/neural-restored-turns.md) separates quotation corrections from additional training chapters.
The [quotation continuity study](../experiments/reports/neural-quote-carry.md) tests carrying predicted pitch across sentences and measures streaming gaps.
The [selected continuous quotation timing](../experiments/reports/neural-continuous-periods.md) edits quiet intervals inside a single quotation in the streaming reader.
The [quoted period study](../experiments/reports/neural-quoted-periods.md) compares contextual and fixed pauses with a speech-preserving waveform control.
The [VITS clock acoustics study](../experiments/reports/neural-vits-clock-acoustics.md) tests whether adapting the decoder recovers spectral detail at the learned pace.
The [VITS waveform detail study](../experiments/reports/neural-vits-waveform-detail.md) compares periodicity and transient losses at the learned pace.
The [VITS pitch study](../experiments/reports/neural-vits-waveform-pitch.md) measures pitch and short-range motion supervision on new chapters.
The [Vocos pitch-matched target study](../experiments/reports/neural-vocos-pitch-matched.md) separates reconstruction headroom from the effect of matching the training targets to predicted pitch.
The [Vocos context capacity study](../experiments/reports/neural-vocos-context-capacity.md) compares two decoder widths, a harmonicity margin and waveform target distillation.
The [text-clock flow study](../experiments/reports/neural-text-clock-flow.md) compares direct and iterative Mel residual prediction with the same predicted phone clock.
The [acoustic context study](../experiments/reports/neural-acoustic-phone-context.md) compares decoder attention over phones and fixed time intervals.
The [vowel envelope study](../experiments/reports/neural-vowel-envelope.md) tests spectral transport losses on matched vowels.
The [repeated clause study](../experiments/reports/neural-parallel.md) also checks sensitivity to pitch tracking settings.
The [confidence experiment](../experiments/reports/neural-reliability.md) compares training losses on the full sentence inventory.
The [pitch response experiment](../experiments/reports/neural-response.md) measures transfer through the acoustic model and vocoder.
The [word prosody study](../experiments/reports/neural-oracle.md) separates training reconstruction from text-only prediction.
The [hierarchy experiment](../experiments/reports/neural-hierarchy.md) tests clause register and feedback from predicted pitch.
The [coordination study](../experiments/reports/neural-coordination.md) compares joint and independent timing, pitch and level prediction.
The [phrase pace study](../experiments/reports/neural-phrase-pace.md) measures rounded durations across the larger inventory.
The [sentence pause study](../experiments/reports/neural-turns.md) measures dialogue and narration gaps in full and streamed playback.
The [live waveform pause study](../experiments/reports/neural-live-waveform-pauses.md) measures sentence timing while preserving the parent's speech samples.
The [pause distribution study](../experiments/reports/neural-pause-distribution.md) tests ordinal durations and lexical continuity on three books.
The [sentence onset study](../experiments/reports/neural-sentence-resets.md) compares joint timing, pitch and intensity in complete and streamed readings.
The [trajectory study](../experiments/reports/neural-mixture.md) compares one, three and six possible pitch contours per sentence.
The [rhythm study](../experiments/reports/neural-rhythm.md) tests joint pitch and duration and calibrates the metrics on repeated readings.
The [passage history study](../experiments/reports/neural-history.md) measures how changing earlier clauses affects the same words.
The [discrete contour study](../experiments/reports/neural-codes.md) separates acoustic reconstruction from text prediction.
The [pitch motion study](../experiments/reports/neural-shape.md) tests clause register, pitch peaks and movement on a fixed clock.
The [comma timing study](../experiments/reports/neural-joins.md) evaluates the speech and silence on both sides of a printed comma.
The [short aside study](../experiments/reports/neural-asides.md) tests joint timing across two commas and the words between them.
The [connected speech study](../experiments/reports/neural-link.md) tests discrete linkage, acoustic supervision and missing final consonants.
The [acoustic representation study](../experiments/reports/neural-codec.md) compares mel, continuous and quantized residual prediction with reconstruction.
The [predicted timing study](../experiments/reports/neural-retime.md) compares aligned and free phone clocks, voiced phase and waveform supervision.
The [blind replication](../experiments/reports/neural-repeat.md) checks longer passages, identical controls, reversals and harmonicity.
The [delivery study](../experiments/reports/neural-delivery.md) compares shared and separate predictors of dialogue prosody and pause energy.
The [acoustic grouping study](../experiments/reports/neural-modes.md) tests reporting verbs on chapter folds and new dialogue.
The [inflection study](../experiments/reports/neural-inflection.md) tests word accents, whispered speech and the upper pitch limit.
The [upper register study](../experiments/reports/neural-upper.md) extends decoded pitch beyond 400 Hz and checks spontaneous use.

## Rebuild

Use the [private corpus setup](handoff.md), Python 3.13, NumPy, SciPy,
PyTorch 2.11 with CUDA and praat-parselmouth 0.4.7. Provide the UK pronunciation
dictionary at local/cori-speech/hard20/pronunciation.dict or pass --dictionary
to the CLI. Install espeak-ng on PATH for unfamiliar words. Keep model files and audio in ignored local/.
For [context training](../experiments/reports/neural-context.md), install ufal.udpipe 1.4.0.1
and place the English EWT tagger at
local/cori-speech/hard20/english.udpipe. The CLI runs without that tagger.
For Joint 8 training and playback, also install safetensors and prepare
the [two BERT files](../experiments/reports/neural-semantics.md#local-setup) locally.
The [selected sentence pitch model](../experiments/reports/neural-sentence-pitch.md) also requires the [stress dictionary](../experiments/reports/neural-segments.md#setup).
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
mkdir -p "$w/hifigan"
curl -fL https://huggingface.co/speechbrain/tts-hifigan-ljspeech/resolve/17fbdc3aae35b81e1554111fa54eab5f2b70cedb/generator.ckpt -o "$w/hifigan/generator.ckpt"
python -m training.corpus.control_data "$w/four-books" "$w/control-all"
python -m training.corpus.control_clause "$w/four-books" "$w/control-all" "$w/clause-units.json"
python -m training.corpus.reading_data "$w/four-books" "$w/clause-units.json" "$w/mel22"
for seed in 320 321; do
  python -m training.fit.reading_net "$w" "$w/readnet-$seed" --seed "$seed" --steps 1500
done
python -m training.fit.reading_net "$w" "$w/binned" --steps 3500 --arch attention --pitch-bins
python -m training.fit.reading_net "$w" "$w/contour" --seed 321 --steps 3000 --arch attention --pitch-bins --contour --warm "$w/binned/attention.pt"
mkdir -p "$w/neural"
python -m training.fit.reading_gaps "$w/four-books" "$w/contour/attention.pt" "$w/gap-comma" --seed 321
python -m training.fit.reading_pronunciation "$w" "$w/gap-comma/attention.pt" "$w/diction"
python -m training.fit.reading_air "$w" "$w/diction/attention.pt"
python -m training.fit.reading_inhale "$w" "$w/air322/attention.pt"
python -m training.fit.reading_pronunciation "$w" "$w/long322/attention.pt" "$w/air-glides" --glides
for seed in 322 323; do
    python -m training.fit.reading_net "$w" "$w/phrase$seed" --seed "$seed" --steps 2400 \
        --pitch-bins --arch attention --contour --phrase --warm "$w/gap-comma/attention.pt"
done
python -m training.fit.reading_melody "$w/duet" "$w/air-glides/attention.pt" \
    "$w/phrase322/attention.pt" "$w/phrase323/attention.pt"
python -m training.fit.context_trials "$w/context" --listen
python -m experiments.neural.vowel_trials "$w/side"
python -m training.fit.form_trials "$w/side/selected/attention.pt" "$w/forms2"
python -m training.fit.contour_trials "$w/forms2/learned/attention.pt" "$w/bands"
python -m training.fit.semantic_trials "$w/bands/balance348/attention.pt" "$w/semantics"
python -m training.fit.segment_trials "$w/semantics/joint8/attention.pt" "$w/seg-long" \
    --modes wide --seeds 364 365 366 367 --epochs 40
python -m experiments.neural.contrast_trials "$w/contrast"
python -m training.fit.sentence_pitch "$w/arcs2" --modes expressive --seeds 413 414 415 416
python -m training.fit.breath_trials "$w/breathsB" --modes wide --seeds 419 420 421 422
python -m training.fit.punctuation_trials "$w/punctS" --sentence --modes mark --seeds 425 426 427 428
python -m experiments.neural.attribution_trials "$w/attribution"
python -m training.corpus.inventory_joins "$w/joins" "$MFA_ROOT_DIR/pretrained_models"
python -m training.corpus.joined_inventory "$w/joins" "$w/dash-joins" --breaks
python -m experiments.neural.relative_levels local/relative-train --freeze
python -m experiments.neural.relative_trials local/relative-train "$w/relative"
python -m training.fit.paragraph_trials "$w/paragraph"
python -m experiments.neural.unmarked_layout "$w/layout"
python -m experiments.neural.cadence_data local/cadence-train
python -m experiments.neural.cadence_trials local/cadence-train "$w/cadence-joint"
python -m training.fit.inverted_trials local/relative-train "$w/inverted"
# Prepare the three catalogue dialogue inventories before this final step.
r=local/continuous-periods
python -m experiments.neural.quoted_periods "$w/catalog-92/sources" "$w/inverted/attention.pt" "$r/heads"
python -m experiments.neural.continuous_periods "$w/inverted/attention.pt" "$r/heads" "$r"
cp "$r/quiet/neural.pt" "$w/neural/neural.pt"
```

The final pause head requires the [catalogue inventories and dialogue
transcripts](../experiments/reports/neural-picture-dialogue.md). The original
four-book reader is retained at `$w/inverted/attention.pt`. Earlier experiments
using the installed checkpoint predate the continuous quotation update.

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
converts the predicted mel spectrogram into a speech waveform.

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
python -m experiments.evaluation.modern_readings "$w/new-binned" attention --models "$w/binned"
python -m experiments.evaluation.reading_trials "$w/binned/attention.pt" "$w/test-binned"
python -m experiments.evaluation.reading_trials "$w/contour/attention.pt" "$w/test-contour"
python -m unittest discover -s tests -t .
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
qualification yet. The CLI also supports [sentence streaming](../experiments/reports/neural-stream.md).
Blind listening and fresh prose outside development remain open.

See [word-level results and pause selection](../experiments/reports/neural-timing.md) and
[phrase context and pronunciation](../experiments/reports/neural-phrase.md) for the current
CLI checkpoint and remaining acoustic deficits. See [separate timing and
unprinted pauses](../experiments/reports/neural-breaks.md) for the next two comparisons. The current
default adds [neural pause decoding](../experiments/reports/neural-air.md), [breathing and restored
glides](../experiments/reports/neural-inhale.md) and [independent pitch prediction](../experiments/reports/neural-melody.md) to Diction.
The current CLI also adds [context-sensitive pronunciation](../experiments/reports/neural-context.md).
The [waveform loss experiments](../experiments/reports/neural-colour.md) improved spectral agreement
without a clear listening preference. The selected checkpoint adds a
[localized vowel correction](../experiments/reports/neural-detail.md) and
[contextual function words](../experiments/reports/neural-forms.md) to Context. It calibrates
[pitch movement at four time scales](../experiments/reports/neural-contour.md).
The [generator adaptation trials](../experiments/reports/neural-vocoder.md) tune the final HiFi-GAN layers and measure spectral movement.
The [reconstruction compensation study](../experiments/reports/neural-vocoder-reconstruction.md) compares mel and multi-resolution losses through the frozen generator.
The [pitch reset experiments](../experiments/reports/neural-resets.md) show why the pitch encoders retain full context.
The selected reader adds [contextual pause prediction](../experiments/reports/neural-semantics.md).
The [word timing and pitch experiments](../experiments/reports/neural-prominence.md) compare contextual duration corrections.
The CLI now uses [contextual phone durations](../experiments/reports/neural-segments.md) with Joint 8.
The earlier [word boundary models](../experiments/reports/neural-boundaries.md) learn where to pause and for how long without punctuation.
The [question contour comparison](../experiments/reports/neural-questions.md) retains Duet.
See [stressed vowel measurements](../experiments/reports/neural-accents.md) for accent training and playback.
The [predicted duration runs](../experiments/reports/neural-predicted-clock.md) test separate phrase and vowel corrections.
The [vowel dynamics and flow experiments](../experiments/reports/neural-dynamics.md) retain [Sentence Mark](../experiments/reports/neural-punctuation.md).
The [pitch-conditioned flow trials](../experiments/reports/neural-pitch-flow.md) test pitch transfer, longer fits and noun pronunciation.
The [sentence peak comparison](../experiments/reports/neural-peaks.md) measures peak placement with full sentence context.
The [joint vowel trials](../experiments/reports/neural-nuclei.md) test timing and pitch at stressed nuclei.
The [level trials](../experiments/reports/neural-levels.md) compare phrase dynamics and waveform feedback.
The [junction trials](../experiments/reports/neural-junctions.md) add pitch, level and pause activity targets to sentence punctuation.
The [dialogue trials](../experiments/reports/neural-dialogue.md) select contextual pauses before reporting clauses.
The [paragraph timing model](../experiments/reports/neural-paragraphs.md) uses blank lines and adjacent clause lengths.
See [sentence phrasing and headings](../experiments/reports/neural-phrasing.md) for the 16 GPU fits and the selected blank-line timing.
The [cadence experiment](../experiments/reports/neural-cadence.md) adjusts pitch and level just before a predicted pause.
The [expression trials](../experiments/reports/neural-reactions.md) compare sentence pitch curves and select quieter verb-first reporting phrases.
The [style trials](../experiments/reports/neural-style.md) compare learned style codes with direct prediction and repair dental fricatives.
The [phonation trials](../experiments/reports/neural-phonation.md) compare spectral and waveform changes for whispered speech.
The [source balance trials](../experiments/reports/neural-source.md) measure harmonic energy and identify a pronunciation error in Reuben.
The [reporting voice model](../experiments/reports/neural-relative.md) learns how far to lower the voice after direct speech.
The [quotation boundary trials](../experiments/reports/neural-transitions.md) repair lost separators and compare pitch and timing changes at switches.
