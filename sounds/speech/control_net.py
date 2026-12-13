# SPDX-License-Identifier: GPL-3.0-only
"""Text-side controller and matched differentiable audio experiments."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from bank import SILENCE
from control_data import check
from control_clause import WIDTH
from control_synth import BANDS, HOP, KINDS, SR, Synth, scale, TABLES, PERIOD

from neural_wave import NEURAL, WaveHead

ENGINES = (*KINDS, *NEURAL)
VALID = {5, 110, 211, 326}
WINDOW = 96


def context(labels, onset, vocab):
    ids = np.array([vocab.get(p, 0) for p in labels])
    edge = np.asarray(onset)
    def nearby(x):
        return np.lib.stride_tricks.sliding_window_view(np.pad(x, 2), 5)
    return np.concatenate([nearby(ids), nearby(edge)], axis=1)


def expand(features, counts):
    idx = np.repeat(np.arange(len(counts)), counts)
    duration = counts[idx]
    frac = (np.arange(len(idx))+.5-np.repeat(counts.cumsum()-counts, counts))/duration
    return np.column_stack([features[idx], np.log(duration/7), frac*2-1]).astype(np.float32)


class FrameNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class Controller(nn.Module):
    def __init__(self, size, kind, clauses=False, pitch_head=False):
        super().__init__()
        self.pitch_head = pitch_head
        self.features = 10+WIDTH if clauses else 10
        self.embed = nn.Embedding(size, 24)
        self.encode = nn.Sequential(nn.Linear(115+self.features, 192), nn.SiLU(), nn.Linear(192, 128))
        self.duration = nn.Linear(128, 1)
        self.clock = nn.Linear(2, 128)
        self.blocks = nn.ModuleList(nn.Sequential(
            FrameNorm(128), nn.SiLU(), nn.Conv1d(128, 128, 3, padding=d, dilation=d))
            for d in (1, 2, 4, 8, 4, 2, 1))
        self.wave = WaveHead(kind) if kind in NEURAL else None
        channels = 2 if self.wave else 2+2*BANDS+(TABLES if kind == "wavetable" else 0)
        self.head = nn.Linear(128, channels)

    def phones(self, x):
        emb = self.embed(x[..., :5].long()).flatten(-2)
        h = self.encode(torch.cat((emb, x[..., 5:self.features]), -1))
        return h, self.duration(h).squeeze(-1)

    def forward(self, x):
        h, dur = self.phones(x)
        h = (h+self.clock(x[..., -2:])).transpose(1, 2)
        for block in self.blocks:
            h = h+block(h)
        y = self.head(h.transpose(1, 2))
        if self.wave:
            logit = y[..., 0].float()/4 if self.pitch_head else y[..., 0]
            hz = 194*torch.exp(.78*torch.tanh(logit))
            # In supervised mode, keep oscillatory gradients out of the F0 head.
            phase_hz = hz.detach() if self.pitch_head else hz
            return self.wave(h.transpose(1, 2), phase_hz), dur, y[..., 1], hz
        controls = decode(y)
        return controls, dur, y[..., 1], controls[..., 0]


def decode(y):
    hz = 194*torch.exp(.78*torch.tanh(y[..., :1]))
    log_gain = -5+6*torch.tanh(y[..., 2:2+2*BANDS]/6)
    voice = F.logsigmoid(y[..., 1:2])
    tone, noise = log_gain.chunk(2, -1)
    controls = torch.cat((hz, tone+voice, noise), -1)
    if y.size(-1) > 2+2*BANDS:
        controls = torch.cat((controls, y[..., 2+2*BANDS:].softmax(-1)), -1)
    return controls


def dataset(folder, device):
    clips = []
    vocab = {SILENCE: 1}
    for path in sorted(folder.glob("*.npz")):
        track = int(path.stem.split("-")[0])
        check(dict(id=path.stem, track=track, role="inventory"))
        with np.load(path) as row:
            labels = row["labels"].tolist()
            if track not in VALID:
                for p in labels:
                    if p != "?":
                        vocab.setdefault(p, len(vocab)+1)
            clips.append((track, labels, row["onset"], row["idx"], row["x"], row["f0"]))
    xs, waves, starts = [], [], [[], []]
    offset = 0
    for track, labels, onset, idx, wave, pitch in clips:
        counts = np.bincount(idx, minlength=len(labels))
        x = expand(context(labels, onset, vocab), counts)
        invalid = (np.asarray(labels)[idx] == "?")
        # Require an extra 30 ms guard on both sides of unlabelled speech.
        bad = np.convolve(invalid.astype(int), np.ones(WINDOW+6, int), "valid")
        valid = np.flatnonzero(bad == 0)+3
        starts[track in VALID].append(valid+offset)
        xs.append(np.column_stack((x, pitch)))
        waves.append(wave)
        offset += len(x)
    def tensor(values):
        return torch.from_numpy(np.concatenate(values)).to(device)
    print(len(clips), "clips", offset, "frames", len(vocab), "phones", flush=True)
    return vocab, tensor(xs), tensor(waves).view(-1, HOP), *map(tensor, starts)


class Distance:
    def __init__(self, device):
        self.grids = [(n, torch.hann_window(n, device=device)*2/n,
                       scale(torch.fft.rfftfreq(n, 1/SR, device=device), 48))
                      for n in (256, 512, 1024)]

    def __call__(self, wave, target, valid=None):
        score = 0
        for n, win, mel in self.grids:
            def spectrum(x):
                s = torch.fft.rfft(x.unfold(1, n, HOP)*win)
                return (s.abs().square() @ mel + 1e-9).log()
            delta = (spectrum(wave)-spectrum(target)).abs()
            if valid is None:
                score = score+delta.mean()
            else:
                ends = torch.arange(delta.size(1), device=wave.device)*HOP+n
                keep = ends <= valid.sum(1, keepdim=True)*HOP
                score = score+(delta.mean(2)*keep).sum()/keep.sum().clamp_min(1)
        return score/3


def train(kind, out, data, steps, batch, seed, warm=None, pitch_head=False):
    vocab, x, pcm, train_ids, test_ids = data
    device = x.device
    torch.manual_seed(seed)
    clauses = hasattr(train_ids, "sample")
    rng = np.random.default_rng(320)
    net = Controller(len(vocab)+1, kind, clauses, pitch_head).to(device)
    print(kind, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    table = None
    params = list(net.parameters())
    if kind == "wavetable":
        init = torch.randn(TABLES, PERIOD, device=device)*.2
        init[:, 0] += 4
        table = nn.Parameter(init)
        params.append(table)
    if warm:
        previous = torch.load(warm/(kind+".pt"), map_location=device, weights_only=True)
        if previous["kind"] != kind or previous["vocab"] != vocab or previous.get("clauses", False) != clauses:
            raise ValueError("Incompatible previous controller")
        if previous.get("pitch_head", False) != pitch_head:
            raise ValueError("Incompatible pitch head")
        net.load_state_dict(previous["net"])
        if table is not None:
            with torch.no_grad():
                table.copy_(previous["tables"])
    torch.cuda.reset_peak_memory_stats()
    if clauses:
        # The same unit indices and validation partition for all decoder widths.
        torch.manual_seed(320)
    def bank():
        if table is not None:
            return (table-table.mean(-1, keepdim=True))/table.std(-1, keepdim=True).clamp_min(.01)
    metric = Distance(device)
    optimizer = torch.optim.AdamW(params, lr=.00045 if warm else .0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00012)
    def sample(ids):
        if clauses:
            return ids.sample(batch*WINDOW, rng)
        start = ids[torch.randint(len(ids), (batch,), device=device)]
        return start[:, None]+torch.arange(WINDOW, device=device)
    tests = [sample(test_ids) for _ in range(8 if clauses else 1)]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    def losses(index):
        valid = index >= 0
        rows = x[index].float().masked_fill(~valid[..., None], 0)
        def mean(cost):
            return (cost*valid).sum()/valid.sum()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=kind in NEURAL):
            prediction, duration, voice, hz = net(rows[..., :-1])
        f0 = rows[..., -1]
        voiced = (f0 > 0).float()
        pitch = mean((hz.float()/f0.clamp_min(1)).log().abs()*voiced)
        voicing = mean(F.binary_cross_entropy_with_logits(voice.float(), voiced, reduction="none"))
        timing = mean(F.smooth_l1_loss(duration.float(), rows[..., -3], reduction="none"))
        if net.wave:
            wave = prediction
        else:
            noise = torch.randn((index.size(0), index.size(1)*HOP), device=device) if net.training else None
            wave = Synth(kind, device, bank())(prediction, noise)
        spectral = metric(wave, pcm[index].float().flatten(1), valid if clauses else None)
        return torch.stack((spectral, pitch, voicing, timing))
    weights = torch.tensor([1., 3., .35, .5], device=device)
    start = time.monotonic()
    best = float("inf")
    for i in range(1, steps+1):
        optimizer.zero_grad(set_to_none=True)
        costs = losses(sample(train_ids))
        (costs @ weights).backward()
        nn.utils.clip_grad_norm_(params, 2.)
        optimizer.step()
        schedule.step()
        if i in (1, 50, steps) or i%250 == 0:
            net.eval()
            with torch.no_grad():
                val = torch.stack([losses(test) for test in tests]).mean(0)
            net.train()
            score = float(val @ weights)
            if not np.isfinite(score):
                raise ValueError("Nonfinite control loss")
            if score < best:
                best = score
                temp = out/(kind+".tmp")
                torch.save(dict(net=net.state_dict(), vocab=vocab, step=i, kind=kind, clauses=clauses, pitch_head=pitch_head,
                                tables=None if table is None else bank().detach(), seed=seed, validation=val.tolist()), temp)
                temp.replace(out/(kind+".pt"))
            print(kind, i, list(np.round(val.tolist(), 4).tolist()), round(time.monotonic()-start, 2),
                  "s", round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kinds", nargs="+", choices=ENGINES, default=["frames", "conv"])
    parser.add_argument("--pitch-head", action="store_true", help="Use only supervised F0 gradients for the neural pitch head")
    parser.add_argument("--warm", type=Path, help="Start a new schedule from previous best weights")
    parser.add_argument("--clauses", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=320)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("Expected positive steps and batch size")
    args.out.mkdir()
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if args.clauses:
        from clause_batches import load
        data = load(args.data, args.clauses, "cuda", VALID)
    else:
        data = dataset(args.data, "cuda")
    for kind in args.kinds:
        train(kind, args.out, data, args.steps, args.batch, args.seed, args.warm, args.pitch_head)
