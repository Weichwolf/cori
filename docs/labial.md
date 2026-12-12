# Rounded stops in text and MIDI

Start with the compressed [elastic voice](pause-placement.md). Its phone
normalization removes secondary lip rounding. The UK dictionary marks
602 winning entries with ʷ. In the base bank only one of 186 normalized
/k/ positions came from a rounded stop, at the end of a transition.

Retain the original indices on the text side. Match them against the
contextual pronunciation after vowel linking. Insert /w/ at matching
positions with a recorded path. Expand the syllabic lateral after this
glide into schwa plus /l/. This permits the second dictionary realization
of “equal”. Leave “two” and “queue” alone. A missing path still loses
rounding. Matching repeated phones after a pronunciation change can be
ambiguous.

## Inventory search

Count usage on 4,113 inventory texts. Protect dedicated regions, the last
copy of each diphone and all indexed D and L units. Six unused candidates
remain. Rank missing transitions by inventory frequency. Treat a rounded
stop with its release into the next vowel as one three-phone unit. A
virtual /w/ anchor at five sixths of the stop preserves the recording.
Require an internal word boundary mask of zero.

An early unconditional /w/ insertion split /ɡ/ from /w/ with two silence
transitions. A first rebuild added three releases including /kwaj/ and
/kwɪ/ and compressed three unrelated units to fit. This changed seven
extra passages and gave 7.33 dB on the 32 texts. Discard that bank.
The retained version uses one unused /t ej/ duplicate at address 1068.
Eight of 80 /ɡwɪ/ candidates met the preliminary page allowance. Select
by duration, source coverage, pitch and level. Check actual pages after
cutting. The bank rebuilt byte for byte at 29,998,846 bytes including
catalogue reserve and metadata. All 2,880 addresses passed MIDI replay.

## Listening and measurement

Compile chapter 6 development texts without reference audio. Compare CPU
replay with the original. Thirty of 32 MIDI files and corresponding WAVs
remain byte identical. The two affected passages use the new recording
once each. Neither passage uses silence fallback. Fresh alignments give
the following word measurements.

| Word | Elastic Mel dB | Rounded Mel dB | Elastic duration error ms | Rounded duration error ms |
|---|---:|---:|---:|---:|
| distinguished | 8.608 | 7.682 | −30 | 0 |
| languages | 9.437 | 10.307 | −50 | −10 |

The glide is audible in both words. The consonant in “languages” still
sounds harder than the original. Its spectral error worsened. In the
new prompt below “queen”, “quite”, “quiet” and “twenty” are clearer.
The voice still has abrupt syllable edges and a narrow pitch range.
A separate “quiet streets” prompt retains the glide before a cluster.

Across 32 passages median Mel moves from 7.31 to 7.29 dB. Pitch and
duration remain 138.57 cents and 30 ms. Six new gaps remain. Extended
gaps rise from 33 to 34. There are 146 impulse candidates, 21 near
boundaries. Two changed words give little evidence for a general gain.
The overlapping 12 passages give 7.25 dB, 128.30 cents and 30 ms.
Hybrid playback matched 5,030,720 CPU frames. Streaming reproduced the
MIDI with no late blocks and 83 ms minimum headroom after startup.
Independent readings remain sealed.

## Reproduction

Use the environment and evaluate_rhythm function from the preceding
experiments. Use fresh output directories.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
python "$s/held_takes.py" "$w/four-books" "$w/elastic" "$w/rounded-uses.json" --jobs 4
python "$s/labial_cover.py" "$w/four-books" "$w/elastic" "$w/rounded-uses.json" "$w/rounded" --limit 1
evaluate_rhythm 32 wide rounded
evaluate_rhythm 12 dev rounded
python tools/check_bank.py "$w/rounded"
python tools/benchmark_synth.py "$w/rounded" "$w/rounded-dev"/*.mid
python "$s/check_stream.py" "$w/rounded" "$w/rounded-stream" --long-first --prose
for b in elastic rounded; do
    python "$s/speech.py" --bank "$w/$b" --midi "$w/$b-quick.mid" --plan "$w/$b-quick.json" \
        'The queen was quite quiet. Twenty quick questions came between us. She spoke two languages with equal ease.'
    python "$s/speech.py" --bank "$w/$b" --from-midi "$w/$b-quick.mid" --wav "$w/$b-quick.wav"
done
```
