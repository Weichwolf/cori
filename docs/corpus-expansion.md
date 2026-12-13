# Cori Samuel solo catalogue and expansion

On 2026-12-13 the LibriVox solo filter returned 30 complete English
projects for reader 92. The extended feeds identify Cori as the sole
reader of each of the 443 listed sections, totaling 148.49 hours at
catalogue durations. This includes the four existing corpus books
and counts raw recording time. The local snapshot is
`local/cori-speech/catalog-92/solo-english.json`.
[Reader catalogue](https://librivox.org/reader/92) · [LibriVox API](https://librivox.org/api/info)

For *Beyond Good and Evil* version 2 the API reports 11 sections in its
summary and lists 12, numbered 0–11 including the preface. Every
listed section credits Cori alone. [Project page](https://librivox.org/beyond-good-and-evil-by-friedrich-nietzsche-2/)

## Selected sources

| LibriVox project | Archive item | Text edition | Assignment |
|---|---|---|---|
| [The Wind in the Willows v5](https://librivox.org/the-wind-in-the-willows-by-kenneth-grahame-3/) (7304) | `wind_willows_1306_librivox` | Gutenberg 27805 | Sections 1–10 inventory candidate, 11–12 development |
| [A Christmas Carol v7](https://librivox.org/a-christmas-carol-version-7-by-charles-dickens/) (9239) | `christmas_carol_7_1410_librivox` | Gutenberg 46 | Whole-book evaluation, all five staves held out |

The Wind in the Willows pilot adds character dialogue and descriptive
narration. Match chapter MP3 names to the extended LibriVox section
feed and check file size and MD5 against Internet Archive metadata.
Keep the original MP3s, exact e-book and manifest under
`local/cori-speech/catalog-92/sources/wind-willows-v5`.
The active model and four-book corpus still use the existing split.
Align the pilot separately and check its text coverage before using
the inventory sections for fitting. Compare a short pilot against
the current four-book training recipe before scaling.

Keep the Dickens book outside fitting, adaptation and model selection.
Use its text to define and freeze an audiobook-length test and
shorter dialogue excerpts. Render the chosen candidate before opening
the reference audio. Keep the text under
`local/cori-speech/catalog-92/sources/christmas-carol-v7`.

## Refresh the catalogue

Request both pages of the same solo filter used by the reader page.
Read each project ID from its catalogue page's RSS link. Retrieve
each extended feed by ID and inspect the section-level language and
reader IDs. The scan should check pagination when the catalogue grows.

```sh
curl -fsSL -H 'X-Requested-With: XMLHttpRequest' \
  'https://librivox.org/reader/get_results?primary_key=92&search_category=reader&sub_category=&search_page=1&search_order=catalog_date&project_type=solo'
curl -fsSL 'https://librivox.org/api/feed/audiobooks/?id=7304&extended=1&format=json'
```
