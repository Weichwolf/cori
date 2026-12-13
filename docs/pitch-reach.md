# Sample selection for high notes

Use [WarpSplit](bend-variants.md) unchanged on the playback side. Test
whether the text compiler can find recordings that reach the requested
pitch without excessive wheel travel. All settings below are development
experiments. No independent chapters were opened.

## Diagnosis and method

In 06-0091 the text model requests 245 Hz on “with” after “kite”.
The MIDI replay measures 154 Hz. The original sample's pitch tracker
returns 317, 308, 148, 143, 140, 267, 272 and 264 Hz over successive
8 ms observations. Octave ambiguity can come from the tracker itself.
Penalize a take in the selection graph when its largest step between
voiced observations within 17 ms exceeds 280 cents. Ramp to full
penalty by 780 cents. Only 14 primary bank entries trigger this rule,
including two at full penalty. The controls use weights 3 and 9.

For the remaining trials keep weight 9 and add a cost for unreachable
pitch. Estimate the accessible pitch interval at each voiced observation.
Allow 45 cents at the attack and near the anticipated next onset at
the last anchor. Increase the allowance by 10 cents/ms after 5 ms up
to three quarters of the available bend range, 225 cents here. This
is a planning heuristic. The MIDI compiler still enforces the actual
onset restrictions. Assign the observation to the nearest phone
anchor and use its word register as the target. Ignore silence anchors.
Charge one point per 100 cents outside the interval over 100 ms,
scaled by the reach weight. The model uses the primary take before
later hold selection and alternate-address routing.

Reach1 and Reach4 penalize both directions. SpanReach1 and SpanReach2
add one or two points per selected take to Reach4 to discourage extra
joins. UpReach4 and UpReach8 penalize only targets above the reachable
interval, with no additional join cost. The directional experiment
follows the observation that Reach4 helped high targets and hurt low ones.

## Chapter 6 development

Use the same 32 passages and 859 matched words. Serialize each MIDI
file from text before opening target audio and play it on CPU.
Independent alignment of identical audio can move the rounded spectral
median by .02 dB here. Stable3 has byte-identical MIDI and replay to
WarpSplit. Its independent alignment reported 7.20 dB. Use the first
reference grid and the first generated grid for each distinct waveform
of a passage throughout the paired comparison below. The pitch column
is the median voiced frame error. Word MAE and the count over 400 cents
use word medians on 818 jointly voiced words. Median duration error is
30 ms throughout. Weak joins and new pauses use the standard separate
joint reports.

| Trial | Mel dB | Pitch cents | Word MAE cents | Over 400 | Duration p90 ms | Weak joins | New gaps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WarpSplit | 7.18 | 138.57 | 155.36 | 35 | 110 | 23/876 | 5 |
| Stable3 | 7.18 | 138.57 | 155.36 | 35 | 110 | 23/876 | 5 |
| Stable9 | 7.20 | 138.57 | 154.66 | 34 | 110 | 23/877 | 5 |
| Reach1 | 7.23 | 137.01 | 154.71 | 35 | 110 | 23/890 | 7 |
| Reach4 | 7.22 | 134.27 | 153.54 | 41 | 102 | 32/950 | 5 |
| SpanReach1 | 7.22 | 132.22 | 153.02 | 41 | 110 | 32/938 | 7 |
| SpanReach2 | 7.23 | 133.24 | 153.57 | 41 | 110 | 35/935 | 7 |
| UpReach4 | 7.20 | 134.97 | 151.85 | 38 | 100 | 29/907 | 6 |
| UpReach8 | 7.22 | 134.27 | 150.40 | 37 | 100 | 34/940 | 5 |

In the separate five-run pitch transfer diagnostic below, the mean
absolute error on 92 phrase-initial words falls from 182.8 cents
to 155.1 with UpReach4 and 140.5 with UpReach8. Mean error against
the text plan falls from 127.1 to 89.9 and 74.6 cents. On 109 final
words the error against the book increases from 125.5 to 132.4 and
130.8 cents. The planner sometimes asks for too much descent.
The mean first-word wheel bend drops from 89 to 72 cents in UpReach8
even as the delivered register rises. Selecting the source changes
which registers are available on one part.

Stable9 replaces the single “with” recording with two takes and
reaches 242 Hz. In direct listening the break after “kite” still
dominates. It lasts 310 ms against 150 ms in the reference, while
“kite” is 200 ms short. In 06-0036 the second “and” runs into “though”
in both upward trials. In 06-0053 “constantly” has compressed stresses
and the sentence finishes early. The large measured pitch regression
on this word in UpReach8 is based on very few voiced comparisons.
The extra pause after “Victor” in 06-0064 persists. New prose about
a parcel on Thursday still sounds syllabic. Keep WarpSplit as a control
and both upward trials for work on phrasing. The lower median of
SpanReach1 comes with more large errors and extra pauses.

UpReach4 uses 29,980,035 bytes under the existing playback accounting.
Its hybrid GPU renderer with CPU filter matched all 12,623,487 CPU
frames exactly. Neither upward trial had early releases or simulated
DIN attack delays. In the long-first streaming test UpReach4 and
UpReach8 started in 4.30 and 4.27 seconds and had 50.6 and 51.7 ms
minimum delivery margin respectively. Both streams replayed identically.
These results apply to this host and workload.

## Reproduction

Load the local environment and the Bash functions variation from
[holds](holds.md) and evaluate_rhythm from [rhythm](rhythm.md).
Use fresh output directories.

```bash
w="$PWD/local/cori-speech"
s=sounds/speech
variation warpsplit stable3 '{"instability_weight":3.0}'
variation warpsplit stable9 '{"instability_weight":9.0}'
variation stable9 reach1 '{"reach_weight":1.0}'
variation stable9 reach4 '{"reach_weight":4.0}'
variation reach4 spanreach1 '{"extra_join_cost":1.0}'
variation reach4 spanreach2 '{"extra_join_cost":2.0}'
variation reach4 upreach4 '{"reach_up":true}'
variation upreach4 upreach8 '{"reach_weight":8.0}'
names=(warpsplit stable3 stable9 reach1 reach4 spanreach1 spanreach2 upreach4 upreach8)
evaluate_rhythm 32 wide "${names[@]}"
runs=()
for name in "${names[@]}"; do runs+=("$w/$name-wide"); done
python "$s/measure_reach.py" "${runs[@]}"
python "$s/measure_pitch_transfer.py" "$w/warpsplit" "$w"/{warpsplit,reach4,spanreach1,upreach4,upreach8}-wide
for name in upreach4 upreach8; do
    python tools/check_bank.py "$w/$name"
    python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
done
python tools/benchmark_synth.py "$w/upreach4" "$w/upreach4-wide"/*.mid
```
