# Blind listening page

The page lets the listener rate A and B independently with `++`, `+`, `=`,
`-`, or `--`. Saving both ratings advances the queue. The higher rating
counts as a preference and equal ratings count as a tie. The quick choices
for either clip, a tie, and rejecting both are also available.
Results include each model's rating distribution and the earlier thumbs-up votes.
It keeps the model mapping and the votes in a local SQLite file.
Each pair has a fixed randomized order, and refreshing or reopening
the page resumes the queue. The page shows the total and remaining counts.
New tests can be added while it is running.

```sh
python -m experiments.evaluation.listening_web serve
```

The default URL is http://127.0.0.1:8876/. Use `serve --host 0.0.0.0`
to open it from another computer on the listening network. The queue
is shared across browsers and assumes one listener.

Add two directories with matching WAV names, matching spoken text
and mono 16-bit PCM at 22.05 or 44.1 kHz. The importer matches active
speech levels and skips identical or previously queued pairs.

```sh
python -m experiments.evaluation.listening_web add passage-panel \
    local/example/first local/example/second --labels parent candidate
python -m experiments.evaluation.listening_web results
```

Keep the database, input WAVs and model files under ignored `local/`.
Use the optional global `--database` argument before the subcommand
to operate an independent queue.
