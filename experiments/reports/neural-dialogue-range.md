# Sentence pitch span and register in dialogue

Keep the parent. In the [opening pause study](neural-opening-pauses.md)
the dialogue panel sounded flat in places. On the inventory clock,
stretching whole sentences improves pitch span while increasing error
at individual words. Predicting a vertical shift helps slightly, with
little advantage over lowering every sentence by the same amount.

## Inventory

Reuse the seed 853 [word contour cache](neural-word-pitch-contours.md).
Exclude its development chapters, recover quotation flags from the
original four books and keep transcript marks for Secret Agent and
Seacole. Require at least eight word halves with at least two voiced
frames each on both clocks. Use chapter number modulo five equal to
three for selection and two for checking. The resulting six-book sample
has 4,571 fitting units from 75 chapters, 440 selection units from 19,
and 1,605 check units from 28. The original reader has seen inventory
chapters. This is an internal screen on whole sentences and complete
clause groups. No independent recordings were used for selection.

Compute the parent pitch from cached text controls plus the frozen scalar
word accent ensemble. Center both curves on the mean predicted pitch of
supported halves, before masking with any measured support. Use P90 minus
P10 over paired half-word means for the range error. Average absolute
point errors first within each sentence and then across sentences.
The checked subset requires at least one vowel frame with independent
pitch agreement in the half. Its mean still includes all voiced frames
in that half. All errors are in cents.

On fitting data, giving each sentence its measured span ratio clipped
to .65–1.55 lowers range error from 129.12 to 21.67 but raises point
error from 163.19 to 165.67. Giving it its median residual clipped to
±277 cents lowers point error to 127.75, and from 174.15 to 129.72 in
the 879 fully quoted units. These are training-only diagnostics.

## GPU fits

Structure uses word and clause counts, quote fraction, start and end quote
state, mixed status, question, exclamation and comma flags, and predicted
pitch center and span. Context adds the mean of the frozen lexical,
semantic and clock features. Use 11 or 858 inputs, a 24 or 64 unit SiLU
hidden layer, 25% dropout, and a zero-initialized tanh output. Span
predicts a scale of .5–1.5 around the predicted center. Joint adds
twice the point error to the span objective. Register predicts a shift
of up to ±277 cents with point error alone. Use AdamW .002 and batches
of 128. Select each seed by its validation objective and average the
three predictions. Each of the 18 fits took about one second on the
RTX 3060 excluding preparation.

| Mean selection cost | 25 | 75 | 150 | 300 | 500 | Steps for 1101/1102/1103 |
|---|---:|---:|---:|---:|---:|---|
| Structure span |115.17|114.90|114.94|114.28|113.95|500/500/500|
| Context span |115.80|113.70|113.50|114.82|117.15|75/150/150|
| Structure joint |411.90|411.85|411.68|411.02|410.83|500/300/500|
| Context joint |412.28|411.40|411.76|413.79|416.40|75/150/75|
| Structure register |148.47|147.79|148.72|148.50|148.95|500/25/75|
| Context register |148.55|149.31|150.12|150.10|149.80|75/25/500|

## Internal check

| Model | Span | Point | Checked point | Fully quoted point (200) | Mixed point (105) |
|---|---:|---:|---:|---:|---:|
| Parent |111.30|150.67|150.04|165.18|191.39|
| Structure span |104.81|153.58|153.08|167.23|198.26|
| Context span |106.28|154.95|154.37|168.23|199.10|
| Structure joint |104.80|152.18|151.62|166.34|194.86|
| Context joint |104.66|152.72|152.07|166.07|194.34|
| Fixed register |111.30|149.48|148.99|163.64|187.86|
| Structure register |111.30|148.33|147.78|163.20|187.02|
| Context register |111.30|147.49|146.76|163.70|186.14|

The register follow-up uses the same internal split. A constant fitted
by weighted median with equal sentence mass is −30.36 cents. Against
that control, equal-weight chapter changes in point MAE are −0.64 cents
for structure and −0.52 for context. Paired 95% bootstrap intervals
over 28 chapters are [−1.25, −0.06] and [−1.92, +0.80] respectively.
Only 19 check units are fully quoted questions or exclamations.
Chapter mix and sample size limit conclusions about dramatic speech.

No waveform candidate advanced from this screen. No listening claim
follows from the control errors. The mixed units remain especially
difficult. Examine where pitch changes within the sentence, particularly
when narration interrupts speech.

~~~bash
. local/env.sh
mkdir -p local/dialogue-range
python -m experiments.neural.dialogue_range local/dialogue-range/data.pt \
  --parent local/vocos-band-anchor/fit/anchor-0.35-853/attention.pt
~~~
