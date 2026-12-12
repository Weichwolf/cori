# Guide alignment and duration experiments

Use the isolated Guide inventory and Frankenstein development chapter 6.
The three development sentences are 06-0091, 06-0047 and 06-0062. They
are exploratory cases. The independent regression excerpts are excluded.
The Guide-only bank deliberately tests whether alignment coverage helps
a modest inventory. The shared 30 MB ceiling includes header and page
overhead. The bank source metadata now follows the selected inventory tracks.

## Reproduction

Start with the corpus environment described in [handoff.md](handoff.md).
Use a fresh output directory tree under ignored local/. The first stage
creates local/guide-lexicon and the remaining stages use local/guide-probe.

```sh
python tools/probe_alignment.py align
python tools/probe_alignment.py build
python tools/probe_alignment.py evaluate
python sounds/speech/check_stream.py local/guide-probe/stock/bank local/guide-stream --long-first
```

Both banks see 397 clips and the same dictionary during text inference.
The enriched alignment removes illustration labels, replaces brackets and
double hyphens with spaces, and uses the UK G2P for missing alphabetic
words in the training text. Unknown phone intervals fell from 330 to 14.
The two builds selected 2,325 and 2,342 samples respectively. The audited
footprints were 29,756,635 and 29,755,760 bytes including metadata.
The evaluation compiles all six performances from text, serializes them
and checks the parsed plan and repeated CPU audio. Only then does it open
the corresponding reference audio. The aligned metrics and level-matched
A/Bs are under comparison/result.

Across 55 words the stock and enriched medians were 7.30 and 7.29 dB,
195.28 and 213.05 cents and 70 ms for both. The respective voiced coverage
was 82.98% and 84.40%. New gaps over 35 ms fell from four to two.
I heard an extra affricate between “which” and “drew”, a broken onset in
“parents” and syllable discontinuities in “communicated” in both banks.
The largest timing misses included “clouds”, “kite” and “string”. For the
ten clause-final words the stock planner requested a median 208 ms less
than the recording. The aligned output was a further median 10 ms below
the plan. For the other 45 words those medians were 10 and 3 ms short.
These differences use the compiler's observed target durations and MFA
boundaries. The two errors need not add up to the median total error.

The original stream checker assumed a pitch wheel. After measuring direct
PCM coverage, note 102 (zero based) in the long-first test lost 147 frames
when MIDI key 36 retriggered with another velocity. Reserving the previous
region's length plus one DIN message interval fixed this case. With local
eSpeak NG 1.52.0, 111 notes and 222 messages replayed byte-identically.
Across 20 fresh processes median startup was 632.0 ms and the maximum
was 651.3 ms. First-block delivery after initialization took 49.0 ms
at the median and 50.6 ms at p95. Worst lead was 398.8 ms with 450 ms
preroll. All 20 MIDI replays were byte-identical to the corresponding
stream. Other loads, banks and longer sequences require separate tests.

## Exploratory ablations

The following separate comparison realigned all six variants together,
so the results can differ slightly from the two-bank alignment above.
Each row is a median across the same three sentences, except for the gap
count and voiced coverage. Pitch errors pool paired voiced frames.

| Variant | Mel dB | F0 cents | Duration ms | Paired voiced frames | New gaps over 35 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 7.30 | 194.69 | 70 | 82.94% | 4 |
| Enriched | 7.29 | 215.19 | 70 | 84.60% | 2 |
| Stock with duration network | 7.36 | 198.07 | 70 | 83.41% | 3 |
| Pitch wheel | 7.51 | 154.48 | 80 | 83.89% | 3 |
| Pitch wheel and loops | 7.57 | 159.31 | 80 | 82.23% | 2 |
| Pitch wheel, loops and duration network | 7.59 | 162.79 | 80 | 84.12% | 3 |

The experimental duration network used PyTorch on CUDA with seed 221,
10,793 matched Guide word observations and 160 full-batch AdamW updates
at 0.01. Two SiLU hidden layers of 48 and 16 units predicted the log
ratio of measured to planned word length with smooth L1 loss (beta 0.18).
Features were clause position, lengths of the clause, spelling and phone
sequence, baseline duration, vowel count, final phone class and dictionary
coverage. Scale the baseline phone lengths by the exponential of the
prediction clipped to [-0.5, 0.65]. “Kite” rose from a 315 ms to a
489 ms target, but both direct banks played it in 290 ms.

The wheel used phrase_pitch.py on 9,231 voiced Guide observations,
bend range 2, detune 96, DIN scheduling, feedback 0.7, bend timing 0.7,
3 ms glide and at most three transition repeats. The loop test used
vowel_loop.py with transitions and duration scale 1, followed by
loop_blend.py. It yielded 548 looped regions and a 29,772,079-byte
audited footprint. All nine bent SMFs passed the early release check
and repeated CPU replay. The full combination still sounded choppy.
The test provides no listening justification for adoption. Keep the
two-bank alignment benchmark and discard the trial models and renders.
