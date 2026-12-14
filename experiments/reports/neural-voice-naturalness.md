# Softness and natural voice quality

The listener identified synthetic vocoder colour as the main weakness.
The four outstanding comparisons have now been answered. The faster
Anchor won on the lift and the earlier Anchor won over the attribution
model on the bus. Both versions of the mother replying and the whispered
walking passage were rejected. No strong approval was recorded. These
are individual prompt judgements. In particular the votes alone cannot
isolate which component produced the synthetic sound.

I replayed the two rejected pairs. The appeal to try again sounds evenly
voiced, with a narrow, slightly buzzing sustained vowel. “Keep walking”
is clearly voiced even though the text calls for a whisper. Changing
register alone did little for either impression.

## Decoder isolation

Use Vocos Anchor as the acoustic parent for the six prompts in
[voice_naturalness.py](../evaluation/voice_naturalness.py). Only change
the decoder between adapted Vocos, HiFi-GAN and BigVGAN v2. Verify
identical Mel tensors and output lengths. Keep gain, air and quote
timing. Use a 48-frame halo for BigVGAN. The walking prompt has the
current pause model, so it differs from the historical voting pair.

In shuffled, level-matched playback, I slightly preferred BigVGAN on
“walking” and “snow”, and HiFi-GAN on “waiting” and “smile”.
Differences on “tomorrow” and “silver spoon” were small. All three
retained the unnaturally uniform vowels and a thin ringing quality at
some word endings. The processor generating waveforms cannot by itself
account for this impression.

For a second diagnostic take the 21 complete inventory passages
1.70–5.50 s long from the inner fold of the earlier retiming panel.
The base reader may have seen these chapters. Reconstruct Cori from
her measured Mel frames, then from the reader's predicted Mel at
aligned phones, pitch, voicing and level. Only this inventory diagnostic
uses measured controls. Neither arm is a text-only benchmark.

I heard the original, measured and predicted versions on “Well, sir,
I saw your son” and “Deprived of this respite”. Both Vocos and BigVGAN
preserved much of Cori's light, changing tone with measured input.
The predicted versions sounded more compressed and buzzy on “son” and
“hardships” and lost definition between syllables. Timing and pitch
were already supplied here. This points to acoustic prediction as
a major contributor to unnatural timbre.

For each recording, compare the same harmonic frames with reference
peak log Mel above −39 dB, HNR above 10 dB and valid harmonicity in
every reading. Balance the mean log level before measuring Mel error.
Report passage averages of frame MAE, median HNR, mean absolute HNR
error, mean absolute adjacent-frame difference and mean absolute
second difference across frequency bins. All values are in dB.

| Input and decoder | Mel | HNR | HNR error | Time | Frequency |
|---|---:|---:|---:|---:|---:|
| Source |0|18.52|0|3.52|8.39|
| Measured Anchor |1.62|18.99|2.09|3.29|8.66|
| Measured HiFi-GAN |2.34|18.09|2.37|3.36|8.15|
| Measured BigVGAN |1.40|18.58|2.00|3.23|8.23|
| Predicted Anchor |4.34|19.94|3.13|2.58|6.52|
| Predicted HiFi-GAN |4.56|18.37|3.29|2.75|6.78|
| Predicted BigVGAN |4.46|19.16|3.54|2.61|6.23|

## Matching local spectral variation

Test whether restoring some missing variation helps. Freeze the
acoustic and Vocos models and fit the existing three-convolution Mel
input adapter on the same 191 inventory readings as the
[projection study](neural-vocos-band-anchor.md). Keep the same 52
inner readings for step selection. Use aligned predictions shifted
to Vocos frame centres and native measured Mel targets. Weight a
pointwise L1 term with an additional distance between distributions
of short patterns. Project five frames by five adjacent bands onto
12 random zero-mean unit filters per update. Step by two frames and
five bands. Sort within each passage and frequency region and compare
corresponding quantiles. Omit padding, four boundary frames and quiet
targets. A constant gain has no effect on these local projections.

Train AdamW at .001 for 600 steps, six complete units per update,
gradient norm limit one. Select by L1 plus .5 times distribution
distance with 48 fixed filters at steps 25, 75, 150, 300 and 600.
All eight fits selected 600 and took 1.9–2.8 s each after preparation
on the RTX 3060. Inner baseline L1 and distribution distance were
.4831 and .1852 in log units.

| Width | Weight | Seed 1511 L1 / distance | Seed 1512 L1 / distance |
|---|---:|---:|---:|
|48|0|.4731 / .1515|.4733 / .1524|
|48|.5|.4799 / .1238|.4780 / .1277|
|96|.5|.4791 / .1194|.4773 / .1257|
|96|1.5|.4899 / .1116|.4869 / .1149|

Compare Plain (48, 0), Patch (96, .5), Repeat (second seed of
Patch) and Strong (96, 1.5). Others use seed 1511. On the same 21
inventory passages with common harmonic support recalculated across
these variants, Patch moved the frequency statistic from 6.50 to
8.35 against 8.33 in the source. Time variation rose from 2.60 to
2.99 against 3.54. HNR error increased from 3.13 to 3.39 and spectral
error from 4.34 to 4.43. Matching marginal detail can also sharpen
the wrong harmonics.

## Independent readings and listening

Lock 12 [Willows paragraphs](../protocols/willows-voice-naturalness.json)
at abeaa3d before fitting, then freeze 60 text-only readings. This
edition is whispered, as already documented in the inversion study.
I missed that during selection. I confirmed whispering on 411-058
and 412-003. Only five original voiced points survived across nine
aligned passages. Exclude Willows from normal voice evaluation.

Reserve 20 more [Moving Picture Girls paragraphs](../protocols/moving-pictures-voice-naturalness.json)
at 899a4df. Take the first four unused paragraphs by SHA-256 of
text per reserved chapter, 10–44 words without digits. Freeze all
100 readings with the same five checkpoints before reference access.
Control and gain files matched byte for byte. Three paragraphs had
insufficient coverage. The 17 aligned readings give pooled medians
over 467 words, 2,788 pitch samples and 1,034 shared HNR points.
Median duration error is 22.88 ms for every reader.

| Model | Mel dB | Pitch cents | HNR error dB | Mel trajectory dB |
|---|---:|---:|---:|---:|
| Anchor |5.815|135.5|3.879|4.703|
| Plain |5.756|135.5|4.095|4.768|
| Patch |5.853|136.7|3.718|4.924|
| Repeat |5.823|135.5|3.910|4.858|
| Strong |5.876|136.4|3.776|4.917|

I heard 30 level-matched shuffled modern readings. Strong sometimes
sounded fuller, especially on “there you are”, but did not consistently
sound softer. The mother and walking examples still had the original
problem. In open comparisons with Cori at the largest mean Mel gain
and regression of Patch, 825-006 “Indeed he is” was too high, hard
and forward. “Ruth and Alice” in 821-055 retained a metallic edge,
loud sibilants and a much more even pace. In the worst passage
821-027, “Help!” sounded almost conversational, missing the alarm,
pitch rise and audible gasps. I heard no clear loops or discontinuities.
Keep Anchor. No new listener panel for this change. Prioritize the
balance between periodic and airy energy inside voiced speech, with
both reference listening and fresh prompts.

## Reproduction

Use the [installed default](../../docs/readers.md), the pinned
[decoder assets](neural-vocoder-alternatives.md), the four-book
inventory and catalogue alignment environment. The run reused cached
isolated chapter words at scoring only. Use a new output directory.

~~~bash
set -eu
. local/env.sh
r=local/voice-naturalness
python -m experiments.evaluation.voice_naturalness "$r/all" --seed 1563
python -m experiments.neural.mel_texture "$r/fit"
python -m experiments.evaluation.mel_texture "$r" --seed 1713
python -m experiments.evaluation.voice_detail "$r"
opts=(--model anchor local/cori-speech/neural/vocos-anchor.pt)
for m in plain patch repeat strong; do opts+=(--model "$m" "$r/$m.pt"); done
for e in willows moving-pictures; do
    book=$e
    if [[ $e == willows ]]; then book=wind-willows-v5; fi
    b=local/cori-speech/catalog-92/sources/$book
    p=experiments/protocols/$e-voice-naturalness.json
    python -m experiments.evaluation.willows_panel "$b/book.txt" "$r/$e-frozen" \
        --edition "$e" --protocol "$p" --vocoder checkpoint "${opts[@]}"
    python -m experiments.evaluation.willows_score "$b" "$r/$e-frozen" "$r/$e-scored" \
        --edition "$e" --protocol "$p" --harmonics --whisper-model local/whisper-align/small-en \
        --mel-breakdown --accents
done
~~~
