# Restoring pitch contrast within words

## Diagnosis

Start with [blend](dental.md). On 52 inventory readings of Frankenstein
the first matched voiced word of a clause averages +141 cents in cases
where the initial word is voiced, against +155 planned and +73 rendered.
The mean pitch wheel command over those initial words is +40 cents.
Clause-final means are −103 recorded, −193 planned and −115 rendered.
These use 214 Hz as zero. The existing word target assigns every vowel
in a word the same base pitch before adding local gestures.

Among 40,789 voiced vowel centres in the Frankenstein inventory, the
9,365 with known primary stress in multisyllabic words average +126
cents. The corresponding word plans average +6. The other books have
different absolute registers. Across all eligible vowels, means for
Frankenstein, A Guide to Men, The War of the Worlds and Black Beauty
are +20, +17, −65 and −12 cents respectively.

## Calibration

Use only inventory chapters for fitting. Recover the actual sequence of
planned vowels, align against normalized phone labels, and retain vowels
at least 35 ms long with voiced centre pitch within 800 cents of 214 Hz.
Use the same 24 ms autocorrelation estimator on recordings and serialized
CPU replay. Short vowels and disagreements can be underrepresented.

Fit two robust linear models. One predicts the recording from text and
the other predicts playback from the same features. Include planned
word register and its neighbours, stress, vowel position, surrounding
phone classes, duration and clause position. Shrink towards 65% of the
word plan with ridge weights 120 and 50 respectively. Run six weighted
least squares solves with a 100-cent Huber threshold. Store only the
difference of coefficients quantized in quarter cents.

Reserve tracks divisible by five during each regression check, then
refit on all eligible inventory tracks. Earlier components used these
tracks. These are diagnostics of the new regressions.

| Target | All | Validation | Word MAE | 65% MAE | Fitted MAE |
|---|---:|---:|---:|---:|---:|
| Four books | 113915 | 23532 | 181.12 | 179.97 | 160.12 |
| Frankenstein | 40789 | 9315 | 167.01 | 166.23 | 145.36 |
| Blend replay | 1629 | 294 | 81.35 | 59.89 | 53.91 |

Apply the scaled correction after sample selection and hold insertion.
Interpolate in cents between vowel centres within each word. The wheel
compiler still handles local gestures, sample selection limits, smoothing
and time compensation. No additional information crosses the MIDI boundary.

* Contour uses all four books. Inflect uses Frankenstein. Both use gain
  1.5 and a 230-cent correction limit.
* Sonorous uses the same fit as inflect with gain 3 and limit 400.
* Stressrise scales the duration-weighted word mean by 0.9 and the
  within-word deviation by 3.5 before clipping at 400 cents.
* Vibrant extends the [GPU register search](melody-search.md) with
  two additional controls for gain and correction limit. Start with
  the vowel correction disabled. Use the same split, seed and loss
  with 46 settings. The selection loss on ten inventory clips falls
  from 453.061 to 451.824 in generation two. Pitch loss falls from
  243.168 to 241.470 and spectral loss rises from 6.996 to 7.012.
  The winner has lift parameters [0.6, 0.33, −42.94, 18.83], glide
  gain 0.64, vowel gain 1.35 and limit 203.7 cents. The calibration
  regressions already used these clips. Development audio stays outside
  all fits and searches.

## Reproduction

Use the commit introducing this document for the initial experiment.
Use fresh directories and the environment from [decoder](decoder.md).
Load variation from [holds](holds.md) and evaluate_rhythm from
[word timing](rhythm.md).

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
b="$w/blend"
f="$w/blend-fit"
python "$s/calibrate_voice.py" "$w/four-books" "$b" "$f" --count 2
python "$s/realign_book.py" "$b/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$f/clean" "$f"
python "$s/measure_pitch_transfer.py" "$b" "$f"
fit_vowels() {
    python "$s/vowel_register.py" "$w/four-books" "$b" "$f" "$w/vreg.npz" "$w/$1.json" "${@:2}"
}
fit_vowels vreg
fit_vowels vread --reading
vowel_voice() {
    params=$(python - "$w/$2.json" "$3" <<'PY'
import json,sys
model = json.load(open(sys.argv[1]))
model.update(json.loads(sys.argv[2]))
print(json.dumps(dict(vowel_register=model)))
PY
)
    variation blend "$1" "$params"
}
vowel_voice contour vreg '{"gain":1.5}'
vowel_voice inflect vread '{"gain":1.5}'
vowel_voice sonorous vread '{"gain":3.0,"limit":400}'
vowel_voice intoned vread '{"gain":0.9,"limit":270,"contrast":2.1}'
vowel_voice stressrise vread '{"gain":0.9,"limit":400,"contrast":3.5}'
python "$s/search_melody.py" "$w/inflect" "$f" "$w/vsearch.json" --vowels --jobs 5
params=$(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["settings"]))' "$w/vsearch.json")
variation blend vibrant "$params"
names=(blend contour inflect sonorous stressrise vibrant intoned)
evaluate_rhythm 32 wide "${names[@]}"
runs=()
for name in "${names[@]}"; do runs+=("$w/$name-wide"); done
python "$s/measure_vowel_register.py" "$b" "${runs[@]}"
```

## Initial development results

All 32 passages use text-only MIDI compilation and independent CPU
replay with the same PCM and patch. F0 is the median pitch error in
cents. Vowel MAE uses the same 732 voiced centres for every run,
matching passage, word position, spelling, vowel sequence and index.
Stress is mean primary pitch minus mean pitch of the remaining
vowels in 70 words where all centres and stress labels are available.
The recording averages 331.7 cents on this subset. Gaps count new
and extended gaps. Weak counts joins below 0.65 periodicity.

| Voice | Mel dB | F0 | Vowel MAE | Stress | Weak | Gaps | Impulse flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blend | 7.29 | 150.64 | 187.8 | 54.7 | 21/874 | 7/35 | 148 |
| Contour | 7.37 | 141.82 | 174.4 | 155.0 | 18/870 | 8/36 | 141 |
| Inflect | 7.33 | 141.82 | 170.8 | 151.2 | 22/872 | 8/36 | 147 |
| Sonorous | 7.34 | 140.45 | 171.7 | 223.5 | 24/870 | 8/36 | 152 |
| Stressrise | 7.28 | 140.45 | 170.2 | 246.6 | 31/872 | 8/34 | 147 |
| Vibrant | 7.29 | 142.37 | 172.1 | 133.0 | 21/872 | 7/33 | 164 |
| Intoned | 7.30 | 138.57 | 169.0 | 187.5 | 24/870 | 9/37 | 151 |

Intoned uses mean gain 0.9, contrast 2.1 and limit 270. Every run
has median word duration error 30 ms. Vibrant improves word pitch
correlation from 0.620 to 0.639 but increases impulse candidates.
No run solves the limited pitch range or the rushed delivery.

I hear more emphasis on “feelings” in 06-0033 with inflect. Sonorous
overstates “animated”. In 06-0073, “interest” stands out more clearly.
In 06-0004 I still hear a rough “marriage” and the pause before “I
cannot” is too short. In 06-0034 the end of “caprice” still sounds
clipped. On “The unexpected invitation delighted Eleanor. She
immediately began to imagine the journey.” the changes are subtle.
The synthesised voice runs “immediately began” together even with
stronger stress. These are informal listening impressions.

Repeating extraction with only the centre probe per vowel changed
the number of eligible labels from 113,915 to 113,922. Reverting to
three probes reproduced the original Frankenstein weights byte for
byte. The autocorrelation voicing gate used batch size as its energy
divisor. The initial results above include this defect.

## Correcting the pitch gate

Commit bf828b2 records the experiment above. Freeze its blend bank and
use the corrected compiler for the following comparison. The gate now
uses mean squared amplitude over the 1,058 samples in each analysis
window after removing DC. The same tone gives the same power and
voicing decision when measured alone or with 127 copies. A second full
inventory extraction with only the centre probe matches all 113,903
tracks, feature rows and pitch labels obtained with three probes.
Old matrices are incompatible. Use a fresh path after changing audio,
alignments or extraction code. The cache signature covers the split
manifest and the planner files.

Recompile all 52 inventory readings. The change affects 51 MIDI files
and all 32 development files. Steady is the unchanged blend bank
compiled with the corrected gate. Refit both regressions and use the
same settings as intoned for measured. On 9,314 of 40,784 natural
Frankenstein vowels, validation MAE moves from 167.01 to 145.37 cents.
On 285 of 1,628 replay vowels, validation MAE moves from 81.21 to 53.02.

```sh
variation blend steady '{}'
f="$w/level-fit"
python "$s/calibrate_voice.py" "$w/four-books" "$b" "$f" --count 2
python "$s/realign_book.py" "$b/pronunciation.dict" "$MFA_ROOT_DIR/pretrained_models" "$f/clean" "$f"
python "$s/vowel_register.py" "$w/four-books" "$b" "$f" "$w/register-fit.npz" "$w/level-read.json" --reading
vowel_voice measured level-read '{"gain":0.9,"limit":270,"contrast":2.1}'
evaluate_rhythm 32 wide steady measured
evaluate_rhythm 12 dev measured
python "$s/measure_vowel_register.py" "$b" "$w/steady-wide" "$w/measured-wide"
python tools/check_bank.py "$w/measured"
python tools/benchmark_synth.py "$w/measured" "$w/measured-dev"/*.mid
python "$s/check_stream.py" "$w/measured" "$w/measured-stream" --long-first --prose
```

### Corrected comparison

| Voice | Median Mel dB | Median F0 cents | Word timing ms | Weak joins | New / extended gaps | Impulse candidates |
|---|---:|---:|---:|---:|---:|---:|
| Steady | 7.29 | 148.79 | 30 | 21/874 | 6/34 | 149 |
| Measured | 7.34 | 138.57 | 30 | 28/872 | 8/35 | 142 |

On 773 common centres, mean absolute pitch error falls from 187.9
to 171.0 cents. Resample entire passages with replacement 5,000 times
using seed 611 and recompute the paired vowel-weighted MAE difference.
The central 95% interval is −21.4 to −12.5 cents. This describes
variability on the reused development chapter. It does not account
for selection across experiments. On 86 complete words, mean stress
contrast rises from 60.7 to 196.3 cents versus 327.2 recorded.
The 12 overlapping passages give 7.29 dB, 129.90 cents and 30 ms for
measured. Retain it as a prosody experiment and keep steady as control.
The overall tradeoff remains unresolved.

“Feelings” is more prominent. In 06-0064 both renders still rush
“Cornelius Agrippa” and interrupt the address after “my dear Victor”.
The measured alignment adds a 340 ms pause before “do” where the
recording has none. In the new invitation sentence I hear a distinct
accent on “invitation” but the second sentence still runs together.

A fresh extraction reproduced the corrected regression coefficients
byte for byte. Measured uses 29,995,949 bytes under the conservative
budget, including 348 half-rate samples. All 2,880 addresses passed
replay. The hybrid renderer matched 5,007,651 CPU frames. The 21-block
stream passed with 56 ms minimum headroom after startup. There were
no delayed MIDI attacks or early releases in the 32-passage run.
Independent evaluation and hardware qualification are still open.
