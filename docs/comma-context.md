# Historical pause and renderer experiments

These experiments predate the move to direct neural TTS. No change was
promoted to the historical baseline.

```sh
w=local/cori-speech
python sounds/speech/comma_context.py "$w/four-books" "$w/hard20" "$w/comma-marked.json" --jobs 5
```

Each of three quantized controllers estimates an ordinal distribution with
17 bins from 12,421 inventory commas. The marked variant includes the next
punctuation if it occurs within the five-word preview and cues for reported speech.
Use a fresh output file. Two builds matched byte for byte. Evaluate folds by
chapter modulo five on 4,719 Frankenstein boundaries. To replay a variant, merge
the corresponding output object into a copy of the phrase model. The marked
variant is index 2. Set its optional short_threshold to 0.6 to change only
high-confidence short pauses. Regenerate the 32 development passages using
the procedure in [boundary time](boundary-time.md). Measure the same word
boundaries with measure_boundary_time.py.

| Predictor | Fold gap MAE in ms | Development gap MAE in ms |
| --- | ---: | ---: |
| Prior | 135.74 | 94.63 |
| One word | 134.64 | 100.56 |
| Five words | 124.36 | 100.74 |
| Marked | 122.03 | 101.48 |
| Marked at quantile 0.45 | unmeasured | 103.70 |
| High-confidence short | 127.53 | 88.33 |

On 54 printed commas the apparent fold advantage reversed. The selective
variant improved the flow after “young” in 0046 but left the delivery of
“and said, Ah!” in 0064 too abrupt. Whole-passage median spectral error moved
from 7.15 to 7.16 dB. Separate long-first prose and comma streaming checks for
five-word, marked and selective models had no late blocks, with at least 55 ms
margin once the input had arrived. Under concurrent fitting two earlier trials
missed the deadline. Input wait for five words is extra.

An experimental GPU recurrence with a 2,176-frame history reproduced all
12,644,658 development samples at about 138 ms per warm batch. A separate
synthetic controller-change probe failed, so the CUDA filter was discarded.
The original renderer remains the legacy reference. A separate collection of
calibration readings prepared for that search was never used for training.
