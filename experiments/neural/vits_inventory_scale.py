# SPDX-License-Identifier: GPL-3.0-only
"""Screen larger Piper inventories with matched waveform exposure and validation."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path, PosixPath
import time

from scipy.io.wavfile import read
import torch

from inference.models.vocoder import RATE
from training.corpus.control_data import check as check_inventory
from training.corpus.splits import VALID

BOOKS = (0, 1, 2, 3, 5, 7)
BATCH = 8
SEGMENT = 24576
SEED = 1041
INTERVAL = 160


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def rank(kind, key):
    return sha256(f"vits-full-inventory-v1:{kind}:{key}".encode()).digest()


def split(data, output):
    path = data/"inventory.json"
    manifest = json.loads(path.read_bytes())
    table = data/"train.csv"
    with table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="|"))
    entries = manifest["train"]
    if manifest["sample_rate"] != RATE or len({item["id"] for item in entries}) != len(entries):
        raise ValueError("Expected a unique mono Piper inventory at 22.05 kHz")
    books = defaultdict(lambda: defaultdict(list))
    for index, (entry, row) in enumerate(zip(entries, rows, strict=True)):
        key, track, text = (entry[field] for field in ("id", "track", "text"))
        clip = entry["clip"]
        check_inventory(dict(track=track, id=clip, role="inventory"))
        cut_clip, _, start = key.rpartition("-")
        if track in VALID or row != [f"{key}.wav", text] or cut_clip != clip or not start.isdigit():
            raise ValueError(f"Unexpected inventory entry {key}")
        audio = data/"audio"/row[0]
        rate, samples = read(audio, mmap=True)
        if (rate != RATE or samples.shape != (entry["samples"],) or samples.dtype.name != "int16"
                or digest(audio) != entry["sha256"]):
            raise ValueError(f"Audio differs from the documented inventory for {key}")
        books[track//100][track].append(index)
    if set(books) != set(BOOKS) or min(map(len, books.values())) < 3:
        raise ValueError("Expected at least three audited chapters in each of six books")
    groups = dict(full=[], quarter=[], validation=[])
    chapters = {}
    for book in BOOKS:
        tracks = books[book]
        reserved = sorted(tracks, key=lambda t: rank("validation-chapter", t))[:2]
        chapters[book] = sorted(reserved)
        for track in reserved:
            eligible = sorted(tracks[track], key=lambda i: rank("validation-utterance", entries[i]["id"]))
            groups["validation"].extend(eligible[:8])
        full = [index for track in tracks if track not in reserved for index in tracks[track]]
        quarter = sorted(full, key=lambda i: rank("quarter", entries[i]["id"]))[:(len(full)+3)//4]
        groups["full"].extend(full)
        groups["quarter"].extend(quarter)
    groups = {label: sorted(indices) for label, indices in groups.items()}
    summary = {}
    for label, indices in groups.items():
        selected = [entries[index] for index in indices]
        summary[label] = dict(utterances=len(selected), hours=sum(row["samples"] for row in selected)/RATE/3600,
                              chapters=len({row["track"] for row in selected}),
                              books={book: sum(row["track"]//100 == book for row in selected) for book in BOOKS})
    report = dict(inventory=digest(path), table=digest(table), available=len(entries),
                  validation_chapters=chapters, groups=groups, summary=summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as file:
        file.write(json.dumps(report, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


def load_plan(data, path):
    plan = json.loads(path.read_bytes())
    inventory = data/"inventory.json"
    if digest(inventory) != plan["inventory"] or digest(data/"train.csv") != plan["table"]:
        raise ValueError("Inventory differs from the frozen matched split")
    entries = json.loads(inventory.read_bytes())["train"]
    full, quarter, validation = (plan["groups"][label] for label in ("full", "quarter", "validation"))
    for subset in (full, quarter, validation):
        if not subset or len(set(subset)) != len(subset) or min(subset) < 0 or max(subset) >= len(entries):
            raise ValueError("Invalid example indices in the matched split")
    held = {track for tracks in plan["validation_chapters"].values() for track in tracks}
    if (not set(quarter) < set(full) or {entries[i]["track"] for i in validation} != held
            or held & {entries[i]["track"] for i in full} or len(entries) != plan["available"]):
        raise ValueError("Expected nested fitting sets and separate validation chapters")
    return plan, entries


def fit(args):
    from lightning.pytorch import Trainer, seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from piper_tts.train.vits.dataset import VitsDataModule
    from piper_tts.train.vits.lightning import VitsModel
    from torch.utils.data import Subset

    data = args.data
    plan, _ = load_plan(data, args.plan)
    fitting = plan["groups"][args.arm]
    held = plan["groups"]["validation"]

    class PlannedData(VitsDataModule):
        def setup(self, stage):
            super().setup(stage)
            full = self.train_dataset.dataset
            if len(full) != plan["available"]:
                raise ValueError("Piper skipped prepared examples from the matched inventory")
            self.train_dataset = Subset(full, fitting)
            self.val_dataset = Subset(full, held)

    args.output.mkdir(parents=True)
    seed_everything(args.seed, workers=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    module = PlannedData(data/"train.csv", args.cache, "en-gb-x-rp", args.output/"config.json",
                         "cori-inventory", audio_dir=data/"audio", trim_silence=False,
                         batch_size=BATCH, num_workers=2, length_bucketing=True, segment_size=SEGMENT,
                         validation_split=0., num_test_examples=0)
    with torch.serialization.safe_globals([PosixPath]):
        source = torch.load(args.parent, weights_only=True, map_location="cpu", mmap=True)
    config = {key: value for key, value in source["hyper_parameters"].items() if key != "_instantiator"}
    if config["num_speakers"] != 1 or config["sample_rate"] != RATE:
        raise ValueError("Expected a single-speaker 22.05 kHz VITS parent")
    config.update(segment_size=SEGMENT, batch_size=BATCH, warmstart_ckpt=None,
                  vocoder_warmstart_ckpt=None, mos_metric="none",
                  learning_rate=.00007, learning_rate_d=.00006, lr_decay=1., lr_decay_d=1.)
    model = VitsModel(**config)
    model.load_state_dict(source["state_dict"], strict=True)
    del source
    checkpoints = ModelCheckpoint(dirpath=args.output/"checkpoints", filename="step-{step:04d}",
                                  auto_insert_metric_name=False, save_top_k=-1, every_n_train_steps=2*INTERVAL,
                                  save_on_train_epoch_end=False, save_weights_only=True)
    trainer = Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", max_steps=2*args.batches,
                      max_epochs=-1, val_check_interval=INTERVAL, check_val_every_n_epoch=None,
                      num_sanity_val_steps=0, enable_progress_bar=False, enable_model_summary=False,
                      log_every_n_steps=25, callbacks=[checkpoints],
                      logger=CSVLogger(args.output, name="metrics"), default_root_dir=args.output)
    started = time.monotonic()
    trainer.fit(model, datamodule=module)
    if trainer.global_step != 2*args.batches:
        raise ValueError("The continuation did not complete the planned generator and discriminator updates")
    report = dict(arm=args.arm, parent=digest(args.parent), plan=digest(args.plan), seed=args.seed,
                  batches=args.batches, seconds=time.monotonic()-started,
                  peak_mib=torch.cuda.max_memory_allocated()//2**20)
    (args.output/"run.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


def diagnose(args):
    from piper_tts.train.vits.lightning import VitsModel
    from experiments.neural.vits_coverage_diagnostics import measure, read_inputs

    torch.set_num_threads(2)
    plan, entries = load_plan(args.data, args.plan)
    by_book = defaultdict(list)
    for index in plan["groups"]["validation"]:
        by_book[entries[index]["track"]//100].append(index)
    subset = [i for book in BOOKS for i in sorted(
        by_book[book], key=lambda i: rank("diagnostic", entries[i]["id"]))[:4]]
    cases = [(entries[i], read_inputs(args.data, args.cache, i+1, entries[i])) for i in subset]
    report = {}
    for name, path in args.model:
        with torch.serialization.safe_globals([PosixPath]):
            model = VitsModel.load_from_checkpoint(path, map_location="cpu", weights_only=True).eval()
        rows = [dict(id=entry["id"], **measure(model, *values, seed=SEED+i))
                for i, (entry, values) in enumerate(cases)]
        report[name] = rows
        fields = ("posterior_mel", "aligned_prior_mel", "text_to_recorded_time")
        print(name, {field: round(sum(row[field] for row in rows)/len(rows), 5) for field in fields}, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    design = commands.add_parser("split")
    design.add_argument("data", type=Path)
    design.add_argument("output", type=Path)
    train = commands.add_parser("fit")
    for item in ("parent", "data", "cache", "plan", "output"):
        train.add_argument(item, type=Path)
    train.add_argument("arm", choices=("quarter", "full"))
    train.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--batches", type=int, default=480)
    check = commands.add_parser("diagnose")
    for item in ("data", "cache", "plan", "output"):
        check.add_argument(item, type=Path)
    check.add_argument("--model", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    args = cli.parse_args()
    if args.command == "split":
        split(args.data, args.output)
    elif args.command == "diagnose":
        diagnose(args)
    elif args.batches < INTERVAL or args.batches % INTERVAL or args.output.exists():
        cli.error(f"Expected a multiple of {INTERVAL} training batches and an unused output path")
    else:
        fit(args)
