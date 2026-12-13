# Preserving clear and dark L

## Diagnosis

In 06-0099 both “languages” and “Latin” sounded as though they began with
/w/. The left contexts differ, but both used 0289 for the transition into
the vowel. The inventory alignment at track 318, frame 5310743, places
the start of 0289 in the dark final /ɫ/ of “little” in “little and”.
The tokenizer folds /ɫ/, /l/ and /ʎ/ into one label. The second available
recording, 1098, has a clear /l/ from “black” in track 211. Switching
between these two recordings changes the articulation without changing
the pronunciation dictionary.

## Method

Recover the original labels of each region containing /l/ from its
inventory TextGrid. Verify the normalized sequence before accepting any
tag. On flow, 97 of 243 such regions contain /ɫ/. Store a sparse bit mask
indexed by bank order in the text model. Rebuild it after every source
exchange or reorder. The synth needs no extra information.

Score a same-word prevocalic lateral as clear and other laterals as dark.
Charge half the mismatch cost per edge and full cost for an interior
phone. This is a heuristic. Syllabic consonants and linking across words
can violate it. Preserve the original dynamic programming paths when
the feature is disabled.

* Light and clear use costs 4 and 10 on flow.
* Lateral replaces four /l/ to vowel regions originally spanning word
  boundaries with recordings from within words. Onsets broadens the
  exchange to 81 of 94 eligible consonant-vowel regions. Rank candidates
  by word position, alignment coverage, duration, pitch and level.
  Both banks are repacked under the same byte limit.
* Limpid and distinctive add [entry cleanup](melody-search.md) and cost
  10 to lateral and onsets respectively.
* For lucid, survey limpid on 4,113 inventory texts. The survey counts
  selected regions before the extra syllable recovery pass. Of the slots
  that can be replaced while preserving diphone coverage, 62 had zero
  observed selections. Add 18 missing lateral-vowel or vowel-lateral
  combinations with at least five inventory examples each. Require
  compatible key neighbours, voiced endpoints and enough allocated
  pages. Keep the original addresses and regenerate all tags.

## Reproduction

Use the local environment and flow from [word timing](rhythm.md).
Use its evaluate_rhythm function in Bash with fresh output directories.
The initial banks must have no stored lateral tags.

```sh
w="$PWD/local/cori-speech"
s=sounds/speech
c="$w/four-books"
tag_laterals() {
    python "$s/lateral.py" "$c" "$w/$1" "$w/$1-tags.json"
    python - "$w/$1/phrase-model.json" "$w/$1-tags.json" "$2" <<'PY'
from pathlib import Path
import json,sys
path = Path(sys.argv[1])
model = json.loads(path.read_bytes())
model.update(dark_l=json.loads(Path(sys.argv[2]).read_bytes()),lateral_cost=int(sys.argv[3]))
path.write_text(json.dumps(model,ensure_ascii=False,separators=(",",":")))
PY
}
cp -r "$w/flow" "$w/light"
cp -r "$w/flow" "$w/clear"
tag_laterals light 4
tag_laterals clear 10
python "$s/onset_pairs.py" "$c" "$w/flow" "$w/lateral" --lateral
python "$s/onset_pairs.py" "$c" "$w/flow" "$w/onsets"
python "$s/clean_entry.py" "$w/lateral" "$w/limpid"
python "$s/clean_entry.py" "$w/onsets" "$w/distinctive"
tag_laterals limpid 10
tag_laterals distinctive 10
python "$s/held_takes.py" "$c" "$w/limpid" "$w/limpid-uses.json" --jobs 4
python "$s/lateral_cover.py" "$c" "$w/limpid" "$w/limpid-uses.json" "$w/lucid"
evaluate_rhythm 12 dev flow limpid distinctive lucid
evaluate_rhythm 32 wide flow light clear lateral onsets limpid distinctive lucid
python "$s/measure_lateral.py" "$w"/{flow,light,clear,lateral,onsets,limpid,distinctive,lucid}-wide \
    --corpus "$c" --banks "$w"/{flow,light,clear,lateral,onsets,limpid,distinctive,lucid}
python tools/check_bank.py "$w/lucid"
python "$s/check_stream.py" "$w/lucid" "$w/lucid-stream" --long-first --prose
python tools/benchmark_synth.py "$w/lucid" "$w/lucid-dev"/*.mid
for b in flow lucid; do
    python "$s/speech.py" --bank "$w/$b" --g2p english_uk_mfa --midi "$w/$b-lantern.mid" \
        'Lucy left a lantern on the landing, beside a ladder and a pile of maps.'
    python "$s/speech.py" --bank "$w/$b" --from-midi "$w/$b-lantern.mid" --wav "$w/$b-lantern.wav"
done
```

## Listening and measurements

Match by passage, word index, spelling, lateral ordinal and following
same-word vowel when present. Use flow's original alignment throughout.
Compare level-centred Mel spectra over the lateral through the midpoint
of that vowel or the lateral alone otherwise. The 32 passages have 80
common prevocalic and 45 other laterals. Mixed counts measure joins
between different source labels, without claiming an audible error
at each one. Mel columns give means in dB for these two subsets.

| Bank | Mixed / total joins | Before vowel | Other | Other duration MAE ms |
|---|---:|---:|---:|---:|
| Flow | 23/105 | 5.434 | 6.310 | 37.78 |
| Light | 18/103 | 5.377 | 6.147 | 35.11 |
| Clear | 14/103 | 5.361 | 6.046 | 32.89 |
| Lateral | 20/105 | 5.394 | 6.369 | 38.22 |
| Onsets | 20/105 | 5.406 | 6.273 | 37.33 |
| Limpid | 14/103 | 5.373 | 6.112 | 34.22 |
| Distinctive | 14/103 | 5.369 | 5.988 | 32.89 |
| Lucid | 4/103 | 5.379 | 5.856 | 32.89 |

Light improves “Latin” audibly. The longer replacement in lateral
and lucid makes the onset in “languages” clearer too. The automatic
selector chose 80 ms from “Latin” in inventory track 10 among 570
eligible /la/ candidates. The same word occurs in the development text.
No clip from the development chapter was eligible. On the new Lucy
sentence, “ladder” has a clearer onset but “ladder and a” still runs
together. In 06-0099 the ending of “languages” is rough and “Latin”
still has too little pitch movement. The original reading is much
more fluid.

On all 32 passages, median Mel stayed at 7.33 dB, pitch error moved
from 148.90 to 148.48 cents and median word duration error stayed at
30 ms. New and extended gaps fell from 7 and 35 to 6 and 34. Weak
joins fell from 22/846 to 21/857. Impulse candidates fell from 154 to
147 but boundary flags rose from 17 to 18. On 12 passages weak joins
rose from 9/347 to 11/352. Keep lucid for articulation research.
A general listening improvement is still unproven.

Lucid uses 29,929,964 bytes with 337 half-rate samples. All 2,880
addresses passed the bank replay check. After startup the 21-block
stream had 62.6 ms initial headroom. Hybrid playback matched all
5,002,608 CPU frames on the 12-clip set. Hardware qualification and
independent evaluation remain open.
