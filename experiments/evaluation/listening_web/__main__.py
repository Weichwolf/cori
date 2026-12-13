# SPDX-License-Identifier: GPL-3.0-only
"""Queue level-matched, blind listening tests and record preferences and ratings."""

import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import secrets
import sqlite3
from urllib.parse import urlsplit


TRIAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS trial (
    number INTEGER PRIMARY KEY,
    id TEXT UNIQUE NOT NULL,
    fingerprint TEXT UNIQUE NOT NULL,
    panel TEXT NOT NULL,
    pair TEXT NOT NULL,
    a_model TEXT NOT NULL,
    b_model TEXT NOT NULL,
    a_wav BLOB NOT NULL,
    b_wav BLOB NOT NULL
);
"""
VOTE_SCHEMA = """
CREATE TABLE IF NOT EXISTS vote (
    trial_id TEXT PRIMARY KEY REFERENCES trial(id),
    choice TEXT NOT NULL CHECK(choice IN ('a', 'b', 'tie', 'both_bad', 'a_good', 'b_good')),
    submitted TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""
CHOICES = ("a", "b", "tie", "both_bad", "a_good", "b_good")
RATINGS = {2: "++", 1: "+", 0: "=", -1: "-", -2: "--"}
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


@contextmanager
def connect(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def setup(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version < 2:
            db.execute(TRIAL_SCHEMA)
            previous = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vote'").fetchone()
            if previous:
                db.execute("ALTER TABLE vote RENAME TO vote_previous")
            db.execute(VOTE_SCHEMA)
            if previous:
                db.execute("INSERT INTO vote SELECT trial_id, choice, submitted FROM vote_previous")
                db.execute("DROP TABLE vote_previous")
        if version < 3:
            db.execute("ALTER TABLE vote ADD COLUMN a_rating INTEGER CHECK (a_rating IN (-2,-1,0,1,2))")
            db.execute("""ALTER TABLE vote ADD COLUMN b_rating INTEGER
                          CHECK ((b_rating IS NULL) = (a_rating IS NULL)
                                 AND b_rating IN (-2,-1,0,1,2))""")
            db.execute("PRAGMA user_version = 3")


def matched_waves(a, b):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    from experiments.evaluation.listening_pairs import normalize_pcm

    signals = []
    for path in (a, b):
        rate, pcm = wavfile.read(path)
        normalized = normalize_pcm(pcm, rate, path)
        if rate == 44100:
            normalized = resample_poly(normalized, 1, 2)
        signals.append(normalized)
    peak = max(np.abs(signal).max() for signal in signals)
    gain = min(3600, 30000/peak)
    output = []
    for signal in signals:
        with io.BytesIO() as buffer:
            wavfile.write(buffer, 22050, np.rint(signal*gain).astype(np.int16))
            output.append(buffer.getvalue())
    return output


def enqueue(path, panel, a, b, labels):
    first, second = [{wav.stem: wav for wav in directory.glob("*.wav")}
                     for directory in (a, b)]
    if not first or first.keys() != second.keys():
        raise ValueError("Expected the same nonempty set of WAV names across both directories")
    if len(set(labels)) != 2 or not all(label.strip() for label in labels):
        raise ValueError("Use two distinct model names")
    pairs = list(first)
    rng = secrets.SystemRandom()
    rng.shuffle(pairs)
    added = 0
    with connect(path) as db:
        for name in pairs:
            waves = matched_waves(first[name], second[name])
            digest = sorted(hashlib.sha256(data).hexdigest() for data in waves)
            if digest[0] == digest[1]:
                continue
            order = [0, 1]
            rng.shuffle(order)
            left, right = order
            cursor = db.execute(
                """INSERT INTO trial (id, fingerprint, panel, pair, a_model, b_model, a_wav, b_wav)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(fingerprint) DO NOTHING""",
                (secrets.token_hex(16), ":".join(digest), panel, name,
                 labels[left], labels[right], waves[left], waves[right]),
            )
            added += cursor.rowcount
    return added


def pending(db):
    next_id, total, remaining = db.execute(
        """WITH remaining AS (
               SELECT id, number FROM trial
               WHERE NOT EXISTS (SELECT 1 FROM vote WHERE trial_id = trial.id)
           )
           SELECT (SELECT id FROM remaining ORDER BY number LIMIT 1),
                  (SELECT COUNT(*) FROM trial),
                  (SELECT COUNT(*) FROM remaining)"""
    ).fetchone()
    return {"id": next_id, "total": total, "remaining": remaining}


def scores(path):
    with connect(path) as db:
        counts = {}
        for panel, a, b, choice, a_rating, b_rating in db.execute(
            """SELECT panel, a_model, b_model, choice, a_rating, b_rating FROM trial
               LEFT JOIN vote ON id = trial_id ORDER BY number"""
        ):
            key = (panel, *sorted((a, b)))
            results = counts.setdefault(
                key, {"panel": panel, "wins": {a: 0, b: 0}, "very_good": {a: 0, b: 0},
                      "ties": 0, "both_bad": 0, "pending": 0,
                      "ratings": {model: dict.fromkeys(RATINGS.values(), 0) for model in (a, b)}}
            )
            if a_rating is not None:
                results["ratings"][a][RATINGS[a_rating]] += 1
                results["ratings"][b][RATINGS[b_rating]] += 1
            if choice in ("a", "b"):
                results["wins"][a if choice == "a" else b] += 1
            elif choice in ("a_good", "b_good"):
                results["very_good"][a if choice == "a_good" else b] += 1
            else:
                results[{"tie": "ties", "both_bad": "both_bad", None: "pending"}[choice]] += 1
        return list(counts.values())


def handler(path):
    assets = {endpoint: (Path(__file__).with_name(filename).read_bytes(), content_type)
              for endpoint, (filename, content_type) in ASSETS.items()}

    class ListeningHandler(BaseHTTPRequestHandler):
        def reply(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code=200):
            self.reply(code, json.dumps(data).encode(), "application/json")

        def do_GET(self):
            endpoint = urlsplit(self.path).path
            if endpoint in assets:
                body, content_type = assets[endpoint]
                self.reply(200, body, content_type)
                return
            with connect(path) as db:
                if endpoint == "/api/next":
                    self.json(pending(db))
                    return
                match = re.fullmatch(r"/audio/([0-9a-f]{32})/([ab])", endpoint)
                if match:
                    id_, side = match.groups()
                    field = "a_wav" if side == "a" else "b_wav"
                    row = db.execute(f"SELECT {field} FROM trial WHERE id = ?", (id_,)).fetchone()
                    if row:
                        self.reply(200, row[0], "audio/wav")
                        return
            self.json({"error": "Not found"}, 404)

        def do_POST(self):
            if self.path != "/api/vote":
                self.json({"error": "Not found"}, 404)
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.json({"error": "Origin denied"}, 403)
                return
            if self.headers.get_content_type() != "application/json":
                self.json({"error": "Expected a JSON vote"}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256:
                    raise ValueError("Invalid body length")
                request = json.loads(self.rfile.read(length))
                trial = request["id"]
                if not isinstance(trial, str):
                    raise ValueError("Invalid trial")
                a_rating = b_rating = None
                if "choice" in request:
                    choice = request["choice"]
                    if choice not in CHOICES or "ratings" in request:
                        raise ValueError("Invalid choice")
                else:
                    ratings = request["ratings"]
                    a_rating, b_rating = ratings["a"], ratings["b"]
                    if any(type(rating) is not int or rating not in RATINGS for rating in (a_rating, b_rating)):
                        raise ValueError("Invalid ratings")
                    choice = "tie"
                    if a_rating != b_rating:
                        choice = "a" if a_rating > b_rating else "b"
            except (ValueError, TypeError, KeyError):
                self.json({"error": "Invalid vote"}, 400)
                return
            with connect(path) as db:
                if not db.execute("SELECT 1 FROM trial WHERE id = ?", (trial,)).fetchone():
                    self.json({"error": "Trial not found"}, 404)
                    return
                db.execute(
                    """INSERT INTO vote (trial_id, choice, a_rating, b_rating) VALUES (?, ?, ?, ?)
                       ON CONFLICT(trial_id) DO NOTHING""",
                    (trial, choice, a_rating, b_rating),
                )
                next_trial = pending(db)
            self.json(next_trial)

    return ListeningHandler


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, default=Path("local/listening-page/listening.sqlite"))
    sub = cli.add_subparsers(dest="action", required=True)
    serve = sub.add_parser("serve", help="Serve the listening page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8876)
    add = sub.add_parser("add", help="Add identically named WAVs from two directories")
    add.add_argument("panel")
    add.add_argument("first", type=Path)
    add.add_argument("second", type=Path)
    add.add_argument("--labels", nargs=2, required=True, metavar=("FIRST", "SECOND"))
    sub.add_parser("results", help="Show local totals with the mapping revealed")
    args = cli.parse_args()
    setup(args.database)
    if args.action == "serve":
        with ThreadingHTTPServer((args.host, args.port), handler(args.database)) as server:
            server.serve_forever()
    elif args.action == "add":
        print(f"Added {enqueue(args.database, args.panel, args.first, args.second, args.labels)} trials")
    else:
        print(json.dumps(scores(args.database), indent=2))


if __name__ == "__main__":
    main()
