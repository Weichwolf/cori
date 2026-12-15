# SPDX-License-Identifier: GPL-3.0-only
"""Continue Cori's listener-selected VITS weights on longer seven-book readings."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PosixPath
import time

import numpy as np
from scipy.io.wavfile import read
import torch

from experiments.neural.vits_inventory_scale import digest, rank, BATCH, SEGMENT
from inference.models.vocoder import RATE
from training.corpus.control_data import check
from training.corpus.splits import VALID

PARENT = Path("local/vits-inventory-replication/full/checkpoints/step-0960.ckpt")
PARENT_SHA = "ee427fd24d75f05b267aaa8c981eaf9b3fe01c8517d6907630863c7b4707a4f7"
PREVIOUS = Path("local/vits-full-inventory/split.json")
PLAN_SHA = "6215cfe80b84ef8d24c1db9cd83b2f32d29f44f24182a9fecdcf4065f2533acc"


def partition(entries, previous):
    """Hold earlier validation chapters out even when they yield additional units."""
    chapters = {t for group in previous.values() for t in group}
    moving = {row["track"] for row in entries if row["track"]//100 == 8}
    if len(moving) < 3:
        raise ValueError("Missing Moving Picture Girls inventory")
    chapters.update(sorted(moving, key=lambda t: rank("validation-chapter", t))[:2])
    held = []
    for track in sorted(chapters):
        eligible = [i for i, row in enumerate(entries) if row["track"] == track]
        if not eligible:
            raise ValueError("Missing validation chapter")
        held.extend(sorted(eligible, key=lambda i: rank("validation-utterance", entries[i]["id"]))[:8])
    fit = [i for i, row in enumerate(entries) if row["track"] not in chapters]
    if not fit or chapters & {entries[i]["track"] for i in fit}:
        raise ValueError("No independent validation split")
    return fit, held, sorted(chapters)


def audit(data, segment=SEGMENT):
    if digest(PREVIOUS) != PLAN_SHA or digest(PARENT) != PARENT_SHA:
        raise ValueError("Changed validation plan or VITS parent")
    manifest = json.loads((data/"inventory.json").read_bytes())
    if not manifest.get("extended") or manifest["sample_rate"] != RATE:
        raise ValueError("Use the extended inventory")
    entries = manifest["train"]
    with (data/"train.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="|"))
    seen = set()
    peaks = 0
    for entry, row in zip(entries, rows, strict=True):
        key, track = entry["id"], entry["track"]
        check(dict(id=entry["clip"], track=track, role="inventory"))
        if (track in VALID or key in seen or key.rpartition("-")[0] != entry["clip"]
                or row != [key+".wav", entry["text"]] or entry["text"][-1] not in ",.:;?!"):
            raise ValueError(f"Invalid reading unit {key}")
        seen.add(key)
        wav = data/"audio"/row[0]
        rate, signal = read(wav, mmap=True)
        if (rate != RATE or signal.dtype != np.int16 or signal.shape != (entry["samples"],)
                or not segment <= len(signal) <= 16*RATE or digest(wav) != entry["sha256"]
                or not signal.any()):
            raise ValueError(f"Invalid inventory audio {key}")
        peaks += int(signal.max() == 32767 or signal.min() == -32768)
    previous = json.loads(PREVIOUS.read_bytes())["validation_chapters"]
    fit, held, chapters = partition(entries, previous)
    for label, ids in (("fit", fit), ("validation", held)):
        print(label, len(ids), "units", round(sum(entries[i]["samples"] for i in ids)/RATE/3600, 4),
              "hours", Counter(entries[i]["track"]//100 for i in ids), flush=True)
    print("reserved", chapters, "peak limit reached in", peaks, "of", len(entries), flush=True)
    return dict(parent=PARENT_SHA, inventory=digest(data/"inventory.json"), table=digest(data/"train.csv"),
                available=len(entries), fit=fit, held=held, reserved=chapters)


def train(root, epochs, resume, segment=SEGMENT):
    from lightning.pytorch import Trainer, seed_everything, Callback
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from piper_tts.train.vits.dataset import VitsDataModule, LengthBucketSampler
    from piper_tts.train.vits.lightning import VitsModel
    from torch.utils.data import Subset

    data = root/"data"
    plan = audit(data, segment)
    seed = 1801
    seed_everything(seed, workers=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with torch.serialization.safe_globals([PosixPath]):
        source = torch.load(PARENT, weights_only=True, map_location="cpu", mmap=True)
    config = {k: v for k, v in source["hyper_parameters"].items() if k != "_instantiator"}
    config.update(segment_size=segment, batch_size=BATCH, warmstart_ckpt=None,
                  vocoder_warmstart_ckpt=None, mos_metric="none", learning_rate=.00005,
                  learning_rate_d=.000045, lr_decay=.95, lr_decay_d=.95)
    plan.update(seed=seed, config=config)
    if segment != SEGMENT:
        fork = Path("local/vits-long/checkpoints/epoch-11-step-46776.ckpt")
        plan["fork"] = digest(fork)
        if plan["fork"] != "fddd554c7a8d4b4d11976908884e9f6548327608a3423e1dda98d761032bfbb2":
            raise ValueError("Changed epoch twelve checkpoint")
        if resume is None:
            resume = fork
    contract = json.dumps(plan, sort_keys=True, indent=2, default=str)+"\n"
    path = root/"plan.json"
    if path.exists():
        if path.read_text() != contract:
            raise ValueError("Training inputs changed")
    else:
        path.write_text(contract)
    model = VitsModel(**config)
    model.load_state_dict(source["state_dict"], strict=True)
    del source

    class EpochSampler(LengthBucketSampler):
        def __iter__(self):
            self.generator = torch.Generator().manual_seed(seed+model.current_epoch)
            yield from super().__iter__()

    class PlannedData(VitsDataModule):
        def setup(self, stage):
            super().setup(stage)
            full = self.train_dataset.dataset
            if len(full) != plan["available"]:
                raise ValueError("Piper skipped one or more units")
            self.train_dataset = Subset(full, plan["fit"])
            self.val_dataset = Subset(full, plan["held"])

        def train_dataloader(self):
            dataset = self.train_dataset
            sampler = EpochSampler([dataset.dataset.utts[i] for i in dataset.indices],
                                   batch_size=BATCH, drop_last=False)
            return self._make_dataloader(dataset, batch_sampler=sampler)

    class Progress(Callback):
        def on_train_epoch_start(self, trainer, module):
            self.start = time.monotonic()
            print("starting epoch", trainer.current_epoch+1, trainer.num_training_batches, "batches", flush=True)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if batch_idx % 100 == 0:
                print("batch", trainer.current_epoch+1, batch_idx+1, "step", trainer.global_step,
                      "seconds", round(time.monotonic()-self.start, 1),
                      "peak MiB", torch.cuda.max_memory_allocated()//2**20, flush=True)

        def on_validation_end(self, trainer, module):
            print("validation", trainer.current_epoch+1, trainer.global_step,
                  float(trainer.callback_metrics["val_loss"]), flush=True)

    module = PlannedData(data/"train.csv", root/"cache", "en-gb-x-rp", root/"config.json",
                         "cori-long", audio_dir=data/"audio", trim_silence=False,
                         batch_size=BATCH, num_workers=2, length_bucketing=True, segment_size=segment,
                         validation_split=0., num_test_examples=0)
    checkpoints = ModelCheckpoint(dirpath=root/"checkpoints", filename="epoch-{epoch:02d}-step-{step}",
                                  auto_insert_metric_name=False, save_top_k=-1, every_n_epochs=1,
                                  save_on_train_epoch_end=True, save_weights_only=False)
    trainer = Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", max_epochs=epochs,
                      val_check_interval=.5, num_sanity_val_steps=0, enable_progress_bar=False,
                      log_every_n_steps=25, callbacks=[Progress(), checkpoints],
                      logger=CSVLogger(root, name="metrics"), default_root_dir=root)
    with torch.serialization.safe_globals([PosixPath]):
        trainer.fit(model, datamodule=module, ckpt_path=resume)
    print("finished", trainer.current_epoch, trainer.global_step, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--segment", type=int, choices=(SEGMENT, 32768), default=SEGMENT)
    train(**vars(cli.parse_args()))
