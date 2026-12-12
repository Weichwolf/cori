# Recovering the dental D contrast

## Source audit

The [lucid bank](laterals.md) uses the same onset from “they” for
“They” and “David” in the new sentence below. The aligner distinguishes
/d̪/ from /d/ and /dʲ/. All three map to d in the bank. Of 361 regions
containing d, 144 contain a total of 147 dental tokens. All 147 came
from words containing “th”. Explicit /θ/ and /ð/ remain separate.

Reconstruct a sparse mask in source order from inventory alignments.
On the text side match “th” and runs of “d” in order against d, θ and ð.
This avoids interpreting the d in “death” as dental. If counts differ,
only infer dental stops for spellings with “th” and no “d”. This rule
is specific to these dictionary labels and can fail on irregular words.
Charge half the mismatch cost at a region endpoint and full cost inside
a region. Leave fallback paths alone. Keep the masks in the text model
and regenerate them after a bank change. Playback receives only MIDI,
the shared patch and samples.

Survey 4,113 inventory texts before syllable recovery. Keep diphone
coverage, protect L and D regions and require no observed selections.
That leaves 43 exchangeable slots. Rank missing contrasts by inventory
frequency with double weight on D to vowel pairs. Require at least four
examples and prefer releases within the word. For triples, exclude L,
silence and spans longer than 240 ms between outer phone centres.
The triple weight scales their counts. Keep existing key and velocity
assignments. Reject incompatible key neighbours and vowel endpoints
outside 150–280 Hz.

## Reproduction

Use the local environment, the variation function in [holds](holds.md)
and evaluate_rhythm from [word timing](rhythm.md) with fresh outputs.
Use chapter 6 for development only. Compile from text and replay
serialized MIDI on CPU before comparing to the recordings.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
c="$w/four-books"
python "$s/dental.py" "$c" "$w/lucid" "$w/diction" --cost 3
python "$s/dental.py" "$c" "$w/lucid" "$w/dental"
python "$s/held_takes.py" "$c" "$w/dental" "$w/dental-uses.json" --jobs 4
cover_d() {
    python "$s/dental_cover.py" "$c" "$w/dental" "$w/dental-uses.json" "$w/$1" --triple-weight "$2"
}
cover_d alveolar 0
cover_d trio 4
cover_d blend 1
variation alveolar crisp '{"dental_cost":20}'
variation alveolar release '{"dental_release":1.5}'
names=(lucid diction dental alveolar crisp trio release blend)
evaluate_rhythm 32 wide "${names[@]}"
evaluate_rhythm 12 dev lucid alveolar blend
banks=()
runs=()
for name in "${names[@]}"; do
    banks+=("$w/$name")
    runs+=("$w/$name-wide")
done
python "$s/measure_lateral.py" --dental "${runs[@]}" --corpus "$c" --banks "${banks[@]}"
for name in alveolar blend; do
    python tools/check_bank.py "$w/$name"
    python tools/benchmark_synth.py "$w/$name" "$w/$name-dev"/*.mid
    python "$s/check_stream.py" "$w/$name" "$w/$name-stream" --long-first --prose
done
```

## Listening and measurement

* “They waited by the door. David handed his daughter the red umbrella
  and hurried down the road.” Alveolar exchanges 41 slots. Its onset
  from “damp” and “days” gives David a much clearer D. Trio loses this
  contrast. Pacing after the breath is still too rushed.
* “Lucy left a lantern on the landing, beside a ladder and a pile of
  maps.” Alveolar still uses part of “the rim” in “ladder”. Release
  adds 1.5 times the cost on mismatched same-word prevocalic releases.
  This selects “render” instead. I hear little improvement in the
  run of words “ladder and a”.
* In 06-0034, one of the largest pitch errors, trio shortens the
  pause after “liberty” and sounds flat and clipped through “grace”
  compared with the recording.

Blend retains the D in David. In 06-0062 I hear a break between
“and” and “bounding” on both lucid and blend. Only blend's alignment
marks a new gap there (80 ms). Both use regions 0002 and 0010 with
onsets 85 ms apart. The similar low-energy intervals in the waveforms
make this weak evidence for an additional pause.

Match by passage, word index, spelling, D ordinal and following vowel
as in the lateral comparison. Use lucid's original alignment throughout.
V and Other give mean Mel errors in dB for 124 same-word prevocalic
and 127 other matched stops. Mixed counts joins between different
source labels. Two equally wrong halves also count as consistent.
Mel gives the median across words on 32 passages. Gaps count new
and extended pauses over the 35 ms threshold.

| Bank | Mixed | V | Other | Mel | Weak joins | Gaps | Impulse flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| lucid | 67/212 | 5.189 | 5.413 | 7.33 | 21/857 | 6/34 | 147 |
| diction | 57/206 | 5.163 | 5.383 | 7.31 | 24/865 | 6/34 | 148 |
| dental | 48/202 | 5.144 | 5.369 | 7.30 | 24/870 | 6/34 | 148 |
| alveolar | 24/207 | 5.105 | 5.391 | 7.34 | 22/869 | 7/34 | 152 |
| crisp | 4/205 | 5.054 | 5.385 | 7.33 | 27/890 | 7/35 | 155 |
| trio | 43/204 | 5.039 | 5.322 | 7.29 | 19/875 | 8/36 | 146 |
| release | 12/205 | 5.060 | 5.383 | 7.37 | 25/883 | 7/35 | 155 |
| blend | 23/207 | 5.023 | 5.447 | 7.29 | 21/874 | 7/35 | 148 |

Median word duration error stayed at 30 ms. Pitch error was 148.48
cents except for blend at 150.64. Keep blend for pronunciation research
and lucid for comparison. A higher mismatch penalty can improve label
consistency while adding weak joins. The small aggregate differences
on reused development data cannot establish a general improvement.

Alveolar rebuilt byte for byte and uses 29,988,460 bytes, including
the catalogue reserve and metadata. All 2,880 addresses passed replay.
Hybrid GPU playback matched 5,005,868 CPU frames on the overlapping
12-passage set. The 21-block streaming test passed with 43 ms minimum
headroom after startup.

Blend rebuilt byte for byte at 29,995,447 bytes. All 2,880 addresses
passed replay. Hybrid playback matched all 5,006,868 CPU frames.
All 21 blocks streamed with 87 ms minimum headroom after startup.
On 12 passages the median remained 7.25 dB and 30 ms for lucid,
alveolar and blend. Pitch errors were 138.57, 133.97 and 140.18 cents
respectively. The independent chapters remain sealed.
