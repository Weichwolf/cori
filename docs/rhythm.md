# Learning shared timing corrections

Start from [glide](holds.md). Keep the patch fixed. On 345 development
words the text model requests 13.56 ms less than the recording on average.
The assembled samples lose a further 6.60 ms before pitch bend. On the
119 words with multiple aligned vowels those figures are 21.71 and
30.58 ms. Increasing the path duration weight alone barely changes playback.

## Training objective

For each inventory word build a sparse row X containing the milliseconds
contributed by each editable sample. Split recordings that span word
boundaries. Exclude holds and breaths from X while including their time in
the assembled duration. Set y to 70% recorded duration plus 30% text
prediction minus assembled duration. Solve for fractional length changes g
by five iterations of reweighted least squares. Each step uses

    minimize ||sqrt(W) (Xg - y)||² + 425² ||g||²
    W_ii = min(1, 45 ms / |previous residual_i|)

Start with zero gains. Clip each estimate to [-0.17, 0.25]. This approximates
a regularized Huber fit. Store gains above 0.5% magnitude in parts per
thousand. The sparse solve uses CPU. There is no gradient through playback.
The approximation assumes fixed sample choices and ignores pitch bend.
Recompile every text and replay the resulting MIDI to test it.

Of 113,263 aligned inventory words, 23,640 from tracks divisible by five
serve as an internal diagnostic. The linear prediction reduces their mean
absolute error from 54.32 to 46.43 ms. Earlier bank fitting used these
tracks. Refit on all inventory words. Editing between adjacent phone centres
lengthens 851 recordings and shortens 662. The net increase is 4.716 s.
Repacking uses 29,998,390 bytes including the catalogue reserve and metadata.
Two builds matched byte for byte.

The optional MIDI pass measures remaining deficits after ordinary holds.
For words with several vowels, reserve 12 ms and spend up to 90% of the
remainder at up to two eligible vowel centres. Prefer stressed vowels and
reuse the join and pitch costs. Skip unstressed short i and schwa. Opentime
also splits more recordings to expose vowel centres and changes path scoring.

## Reproduction

Use the environment, w, s and variation function from [holds](holds.md).
Keep all outputs under local/. Use fresh directories.

```sh
python "$s/word_residual.py" "$w/four-books" "$w/glide" "$w/word-residual.json" --jobs 5
python "$s/stretch_bank.py" "$w/glide" "$w/word-residual.json" "$w/stretch"
variation glide span '{"span_weight":1.5}'
variation glide syllables '{"syllable_recovery":0.9}'
variation stretch flow '{"syllable_recovery":0.9}'
variation stretch opentime '{"syllable_recovery":0.9,"open_vowel_ms":26,"pair_join_limit":12,"span_weight":0.85}'
evaluate_rhythm() {
    count=$1
    suffix=$2
    shift 2
    runs=()
    cases=()
    for name in "$@"; do
        b="$w/$name"
        o="$b-$suffix"
        python "$s/book_cases.py" "$w/alignment" "$w/full-textgrids" "$b" "$o" --development "$count" --g2p english_uk_mfa
        python "$s/realign_book.py" "$b/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$o/audit" "$o" --alias reuss royce
        python "$s/listening_report.py" "$o/audit"
        runs+=("$o")
        cases+=(--case "$b" "$o")
    done
    python "$s/joint_report.py" "${cases[@]}"
    python "$s/word_budget.py" "${runs[@]}"
}
evaluate_rhythm 12 dev glide span stretch syllables flow opentime
evaluate_rhythm 32 wide glide flow opentime
python "$s/check_stream.py" "$w/flow" "$w/flow-stream" --long-first --prose
python tools/benchmark_synth.py "$w/flow" "$w/flow-dev"/*.mid
```

## MIDI replay

The chapter 6 development sets overlap. Independent readings stay sealed.
The two MAE columns use the first run's fixed reference alignment and
count all words and those with multiple aligned vowels respectively.
Other measures use each run's own alignment. Time is in milliseconds.
Repeat is the fraction of held gate time spent replaying loop content.

| Cases | Variant | MAE | Multi MAE | Median | P90 | Mel dB | F0 cents | Repeat |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|12|glide|52.00|74.45|30|120|7.25|134.27|19.8%|
|12|span|52.03|75.21|30|120|7.30|133.24|20.0%|
|12|stretch|48.12|69.41|30|120|7.27|138.57|22.7%|
|12|syllables|51.39|71.26|30|120|7.32|133.24|19.0%|
|12|flow|47.28|66.39|30|120|7.25|138.57|21.8%|
|12|opentime|44.87|61.60|30|110|7.31|138.57|24.5%|
|32|glide|53.68|75.02|40|120|7.33|148.48|19.7%|
|32|flow|47.33|62.54|30|110|7.33|148.90|21.6%|
|32|opentime|44.98|59.83|30|100|7.36|150.64|24.9%|

On 859 words (287 with multiple vowels) new gaps over 35 ms fall from
eight to seven but extended gaps rise from 32 to 35 for both variants.
Boundary review flags fall from 24 to 17 and 15. One short retrigger
persists across all runs. No early releases or delayed attacks were
reported on the simulated wire. Flow passed 21 streaming blocks with
68 ms initial headroom after startup. On the RTX 3060 the hybrid renderer
with CPU filtering matched all 4,995,227 frames of the 12 CPU renders.
Batch playback took 197 ms plus 19 ms setup versus 465 ms CPU.

Listening to 06-0034, flow gives “philosophy” more space but the end
of “genius” is indistinct. Opentime stretches “caprice” to 560 ms against
620 ms recorded and 420 ms in flow. In 06-0046 the list after “Orlando”
still sounds spliced. “George” takes 260 ms in flow and 280 ms in opentime
against 610 ms recorded. The flow text target is already short at 419 ms.
In 06-0028 the breath and melodic reset before “and decide” are weak
and the following words run together. Keep flow for timing research and
opentime for comparison. Neither establishes a general listening win.
