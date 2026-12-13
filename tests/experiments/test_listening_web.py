# SPDX-License-Identifier: GPL-3.0-only
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import wavfile

from experiments.evaluation.listening_web.__main__ import (
    TRIAL_SCHEMA, VOTE_SCHEMA, connect, enqueue, handler, scores, setup,
)


class ListeningWeb(unittest.TestCase):
    def test_blind_trial_order_and_vote_persist(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root/"first", root/"second"
            first.mkdir()
            second.mkdir()
            for folder, period in ((first, 30), (second, 40)):
                pcm = np.rint(4096*np.sin(2*np.pi*np.arange(4410)/period)).astype(np.int16)
                wavfile.write(folder/"example.wav", 22050, pcm)
            db = root/"trials.sqlite"
            setup(db)
            self.assertEqual(enqueue(db, "test", first, second, ("v1", "v2")), 1)
            self.assertEqual(enqueue(db, "repeat", second, first, ("v2", "v1")), 0)

            with ThreadingHTTPServer(("127.0.0.1", 0), handler(db)) as server:
                thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"

                    def get(path):
                        with urlopen(base+path, timeout=5) as response:
                            return response.read()

                    trial = json.loads(get("/api/next"))
                    id_ = trial["id"]
                    self.assertEqual(trial, {"id": id_, "total": 1, "remaining": 1})
                    a = get(f"/audio/{id_}/a")
                    self.assertNotEqual(a, get(f"/audio/{id_}/b"))
                    self.assertEqual(json.loads(get("/api/next")), trial)
                    self.assertEqual(get(f"/audio/{id_}/a"), a)

                    def vote(choice):
                        request = Request(base+"/api/vote",
                                          data=json.dumps({"id": id_, "choice": choice}).encode(),
                                          headers={"Content-Type": "application/json"})
                        with urlopen(request, timeout=5) as response:
                            return json.load(response)

                    finished = {"id": None, "total": 1, "remaining": 0}
                    self.assertEqual(vote("both_bad"), finished)
                    self.assertEqual(vote("a"), finished)
                    self.assertEqual(json.loads(get("/api/next")), finished)
                    self.assertEqual(scores(db), [
                        {"panel": "test", "wins": {"v1": 0, "v2": 0},
                         "ties": 0, "both_bad": 1, "pending": 0},
                    ])
                finally:
                    server.shutdown()
                    thread.join()

    def test_legacy_vote_migrates_once_with_same_choice_and_timestamp(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp)/"existing.sqlite"
            with connect(db_path) as db:
                db.execute(TRIAL_SCHEMA)
                db.execute(VOTE_SCHEMA.replace(", 'both_bad'", ""))
                db.execute("INSERT INTO trial VALUES (1, 'old', 'f', 'panel', 'pair', 'v1', 'v2', X'00', X'01')")
                db.execute("INSERT INTO vote VALUES ('old', 'tie', '2000-01-01 00:00:00')")
            setup(db_path)
            setup(db_path)
            with connect(db_path) as db:
                self.assertEqual(db.execute("SELECT * FROM vote").fetchall(),
                                 [("old", "tie", "2000-01-01 00:00:00")])
            self.assertEqual(scores(db_path), [
                {"panel": "panel", "wins": {"v1": 0, "v2": 0},
                 "ties": 1, "both_bad": 0, "pending": 0},
            ])


if __name__ == "__main__":
    unittest.main()
