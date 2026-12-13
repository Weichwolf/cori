# SPDX-License-Identifier: GPL-3.0-only
"""Train a stochastic waveform decoder for sustained pauses in Cori's readings."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from bank import SILENCE
from control_data import check
from control_net import VALID
from vocoder import RATE, STEP, SIZE, slaney


def pauses(work):
    """Use trailing silences from complete inventory clauses, omitting both edges."""
    for name, units in json.loads((work/"clause-units.json").read_bytes()).items():
        track = int(name.split("-")[0])
        check(dict(id=name, track=track, role="inventory"))
        with np.load(work/"control-all"/(name+".npz")) as row:
            labels = row["labels"].tolist()
            lengths = np.bincount(row["idx"], minlength=len(labels))
        mel = np.load(work/"mel22"/(name+".npy"))
        for _, end, _, stop, *_ in units:
            n = lengths[stop-1]
            if labels[stop-1] != SILENCE or n < 35:
                continue
            a, b = np.ceil(np.array([end-n, end])*RATE/(100*STEP)).astype(int)
            middle = mel[a+8:b-8]
            if len(middle) >= 12:
                yield track in VALID, middle


class Air(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.scale = nn.Sequential(nn.Linear(80, width), nn.SiLU(), nn.Linear(width, width),
                                   nn.Softplus())
        self.wave = nn.ConvTranspose1d(width, 1, SIZE, stride=STEP, padding=(SIZE-STEP)//2, bias=False)

    def forward(self, mel, noise):
        gain = self.scale((mel+9)/2)
        return self.wave((gain*noise).transpose(1, 2))[:, 0]*.0002


def envelope(x, mel):
    """Keep stop releases, short gaps and voiced edges on the speech path."""
    duration = 7*x[..., -2].exp()
    distance = .5*duration*(1-x[..., -1].abs())
    quiet = ((-4.5-mel.amax(-1))/1.5).clamp(0, 1)
    weight = ((distance-5)/4).clamp(0, 1)*quiet
    weight = weight*((x[..., 2] == 1) & (duration >= 24-.01))
    return F.interpolate(weight[:, None], scale_factor=STEP, mode="linear", align_corners=False)[:, 0]


class Texture(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.air = net.air
        self.inhale = getattr(net, "inhale", None)
        self.mix = getattr(net, "inhale_mix", None)

    def forward(self, x, mel, noise):
        source = mel
        if self.inhale is not None:
            from reading_inhale import condition
            source = condition(self.inhale, x, mel, self.mix)
        return self.air(source.clamp(-11.51, -4), noise)


@torch.inference_mode()
def texture(net, text, x, mel):
    from reading_graphs import exported, run
    if not (exported() or hasattr(net, "air")):
        return None
    # Identical noise for full and chunked playback without touching global RNG.
    seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
    width = net.air_width if exported() else net.air.wave.in_channels
    noise = torch.randn(*mel.shape[:2], width,
                        generator=torch.Generator().manual_seed(seed))
    x = x.to(mel.device)
    samples = run("breath", lambda: Texture(net), x, mel, noise.to(mel.device))
    return samples, envelope(x, mel)


def blend(audio, layer, offset=0):
    if layer is None:
        return audio
    samples, weight = layer
    region = slice(offset, offset+audio.size(-1))
    return torch.lerp(audio, samples[..., region], weight[..., region])


def cost(net, mels, offsets, generator, window, bands):
    starts = offsets[torch.randint(len(offsets), (64,), device=mels.device, generator=generator)]
    target = mels[starts[:, None]+torch.arange(12, device=mels.device)]
    z = torch.randn(64, 12, net.wave.in_channels, device=mels.device, generator=generator)
    # Approximate the smooth mel input produced by the text model.
    smooth = F.avg_pool1d(target.transpose(1, 2), 9, 1, 4, count_include_pad=False).transpose(1, 2)
    y = net(smooth, z)
    stft = torch.stft(y, SIZE, STEP, window=window, return_complex=True)
    pred = (stft.abs().transpose(1, 2) @ bands).clamp_min(1e-5).log()[:, 2:-2]
    delta = pred-target[:, 2:-1]
    drift = pred.diff(dim=1).abs().mean()
    return torch.stack([delta.abs().mean(), delta.mean(1).abs().mean(), drift])


def train(work, checkpoint, seeds, steps):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["kind"] != "reading" or state["vocab"].get(SILENCE) != 1:
        raise ValueError("Expected an acoustic model with silence index 1")
    filename = "attention.pt" if state["attention"] else "local.pt"
    rows = list(pauses(work))
    print("pauses", [sum(v == h for v,_ in rows) for h in (False, True)], flush=True)
    starts = [[], []]
    offset = 0
    for held, mel in rows:
        starts[held].extend(range(offset, offset+len(mel)-11))
        offset += len(mel)
    x = torch.tensor(np.concatenate([m for _,m in rows]), device="cuda", dtype=torch.float32)
    train, val = [torch.tensor(group, device="cuda") for group in starts]
    window, bands = torch.hann_window(SIZE, device="cuda"), slaney().cuda()
    for seed in seeds:
        output = work/f"air{seed}"
        output.mkdir()
        torch.manual_seed(seed)
        model = Air().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        best = float("inf")
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for step in range(1, steps+1):
            opt.zero_grad(set_to_none=True)
            loss = cost(model, x, train, generator, window, bands)
            (loss[0]+loss[1]+.3*(loss[2]-.283).abs()).backward()
            opt.step()
            schedule.step()
            if step in (1,50,steps) or step%250 == 0:
                with torch.no_grad():
                    rng = torch.Generator(device="cuda").manual_seed(320)
                    score = torch.stack([cost(model, x, val, rng, window, bands) for _ in range(12)]).mean(0)
                print(seed, step, score.cpu().numpy().round(4), round(time.monotonic()-start, 2),
                      round(torch.cuda.max_memory_allocated()/2**20), flush=True)
                value = float(score[0]+score[1]+.3*(score[2]-.283).abs())
                if value < best:
                    best = value
                    state.update(air=model.state_dict(), air_step=step, air_seed=seed)
                    torch.save(state, output/filename)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[322, 323])
    cli.add_argument("--steps", type=int, default=2000)
    args = cli.parse_args()
    if args.steps <= 0:
        cli.error("Provide a positive step count")
    train(args.work, args.checkpoint, args.seeds, args.steps)
