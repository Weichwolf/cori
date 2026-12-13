# Function words in connected speech

The selected Learned checkpoint adds 43,296 parameters for the words
“the”, “to” and “and” to [Diphthong](neural-detail.md).
A simpler comparator, Article, works as follows. At each occurrence of “the”, check the next word's first dictionary phone
within the punctuation unit. Use the training phone sequence /d iː/ before
a vowel and retain /d ə/ elsewhere. These are aligner symbols. The acoustic
network learns the dental articulation from recordings. Spelling alone would
mishandle “hour” and “union”. Custom article pronunciations take precedence.
Earlier checkpoints keep their original behaviour.

## Evidence

I heard a clear vowel in Cori's “the affirmative” and reduction in “the
character”. In “and now” the closing stop was more distinct than in “and
rushed down”. The inventory labels give noisy evidence of actual speech.
Among the two main article readings, 958 of 979 before a dictionary vowel
had /iː/, compared with 117 of 7,335 elsewhere. Exclude uncommon variants
from classification throughout. No recording is required at prediction time.

Each of three independent 32-unit SiLU classifiers sees dictionary phones
at both boundaries, neighbouring word lengths, position within a complete
punctuation unit, edge flags and a following vowel flag. Full-batch AdamW
on CUDA, learning rate 0.025, cross entropy, seeds 18, 29, 40 and 51.
Average probabilities at update 50. The experiment also evaluates updates
10, 25 and 100. Validation uses tracks 5, 110, 211 and 326 exclusively.

| Word | Train | Validation | Existing hits | Majority | Vowel rule | Ensemble |
|---|---:|---:|---:|---:|---:|---:|
| the | 8314 | 301 | 271 | 271 | 297 | 297 |
| to | 3616 | 118 | 107 | 107 | 108 | 109 |
| and | 5953 | 174 | 11 | 99 | — | 97 |

All seeds reached 297 article hits by update 25. For “to”, losses fell
from 0.254–0.287 at 10 to 0.157–0.159 at 50, then rose to 0.163–0.176
at 100. For “and”, 104–107 hits at 10 fell to 96–101 at 50 despite
similar cross entropy. Forcing the most likely label can suppress much
of the natural variation. Use listening and acoustic comparisons to choose the deployed reader.

## Listening

New sentences were checked for inventory overlap. I heard each pair
at matched active levels before opening the order key. I preferred Article
on hour, office, union, artist and energy. “The office” and “the evening”
both gained clearer separation. The intended change is easy to recognise,
which limits blinding. With Fulland I preferred the fuller sound in news
and map and the original in code, wind and cloud. The stop in “and tap”
slowed the transition. Conjunction also helped news but sounded heavy in
code. Link gave no convincing advantage in access. The two call files
were identical. Neither rendition of “solar” sounded right.

In chapter six I heard the original first, then two randomized renders.
I preferred Article on 0014, 0020 and especially 0087, where “the oak”
had collapsed into a single syllable. I slightly preferred Diphthong on
0099, “the easiest”. By chance the old voice came first in all four.
The timbre and light breaths were recognisable. The original carried
more emphasis through “blasted stump”, and the synthetic endings sounded
flatter and grainier. I heard no obvious looping or clicks in these pairs.
The small listening sample cannot establish parity with the narrator.

## Same-run chapter comparison

Freeze 32 text-only WAVs per model before opening the targets. All seven
runs matched 859 words, with 30 ms median absolute duration error. Reusing
a development chapter for selection limits generalization claims. Joint
alignment changes the baseline slightly across experiments.

| Reader | Change from Diphthong | Median dB | Median cents |
|---|---|---:|---:|
| Diphthong | none | 5.44 | 101.87 |
| Article | vowel rule for the | 5.43 | 101.87 |
| Link | Article plus learned to | 5.43 | 101.87 |
| Fulland | always /and/ | 5.39 | 103.39 |
| Both | Article plus Fulland | 5.39 | 103.39 |
| Conjunction | learned and | 5.37 | 101.87 |
| Learned | all three classifiers | 5.36 | 101.87 |

Compared with Article, Learned reduced the mean of passage median spectral
errors by 0.062 dB, 95% paired bootstrap reduction 0.019–0.108 dB. In a
second randomized comparison, I preferred Learned for “light and airy”
in 0036 and “and decide” in 0028. I preferred Article in 0099. The more
distinct stop in 0036 helped separate the words but the pause before
“though” still felt rushed relative to Cori.

In ten additional new sentences, I preferred Learned on ride, beans,
phone, app, air, lift and door. Article flowed better on battery and read.
The watch files were identical. “Free and easy” and “And if” linked more
clearly with Learned. Select Learned for the CLI. The limited label gains
for “to” leave its individual benefit uncertain. The 602-cent median
pitch span still falls short of the original 743 cents.

The selected checkpoint rendered on CPU. The ten-sentence stream produced
31.05 s in 5.32 s including startup, first output at 2.95 s. In the
warm test the median first chunk took 39.7 ms, real-time factor 0.064,
peak discrepancy 2.56 PCM units from whole-sentence decoding.

## Reproduction

Start with the [lab environment](../../docs/control-lab.md) and Diphthong. Use fresh
output folders. The CLI only needs the selected checkpoint.

```sh
w=local/cori-speech
python -m training.fit.form_trials "$w/side/selected/attention.pt" "$w/forms2"
for name in article fulland both link conjunction learned; do
    python -m experiments.evaluation.reading_trials "$w/forms2/$name/attention.pt" "$w/test-$name"
done
python -m experiments.evaluation.reading_alignment "$w/weak-read" "$MFA_ROOT_DIR/pretrained_models" \
    "$w"/test-{diphthong,article,fulland,both,link,conjunction,learned}
python -m experiments.evaluation.paired_readings "$w/weak-read" test-diphthong
python -m experiments.neural.colour_playback local/weak-book "$w"/test-{diphthong,article} --seed 11771388322718821209
for name in base article fulland link conjunction; do
    folder="$w/forms2/$name"
    if test "$name" = base; then folder="$w/side/selected"; fi
    python -m experiments.evaluation.modern_readings local/weak-modern/$name attention \
        --models "$folder" --prompts experiments/protocols/modern-forms.json
done
for item in article/2199790584785976260 fulland/8032062670082159323 \
            link/3528499530240507752 conjunction/3999139240655687234; do
    python -m experiments.evaluation.listening_pairs local/weak-modern/{base,${item%/*}}/attention \
        local/weak-blind-${item%/*} --seed ${item#*/}
done
python -m experiments.neural.colour_playback local/learned-book "$w"/test-{article,learned} --seed 17689875244490655007
for name in article learned; do
    python -m experiments.evaluation.modern_readings local/forms-check/$name attention \
        --models "$w/forms2/$name" --prompts experiments/protocols/modern-forms-check.json
done
python -m experiments.evaluation.listening_pairs local/forms-check/{article,learned}/attention local/forms-blind --seed 11035994727433396977
cp "$w/forms2/learned/attention.pt" "$w/neural/neural.pt"
python -m experiments.evaluation.stream_trials local/forms-stream --prompts experiments/protocols/modern-forms-check.json
```
