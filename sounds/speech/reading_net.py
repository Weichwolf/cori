# SPDX-License-Identifier: GPL-3.0-only
"""Single-reader duration, pitch, energy and mel prediction from complete clauses."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from clause_batches import load
from control_clause import WIDTH, STRESS_WIDTH
from control_net import VALID


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation)
        self.mix = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.Dropout(.08))

    def forward(self, x, mask):
        z = self.norm(x)*mask
        return (x+self.mix(self.temporal(z.transpose(1, 2)).transpose(1, 2)))*mask


class PhraseContext(nn.Module):
    """Predict slow changes on a coarser clock with a zero initial contribution."""

    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList(Residual(width, d) for d in (1, 2, 4))
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, h, mask):
        stride = 8
        pad = (-h.shape[1]) % stride

        def pool(x):
            return F.pad(x, (0, 0, 0, pad)).unflatten(1, (-1, stride)).sum(2)

        count = pool(mask.to(h.dtype))
        active = count > 0
        z = pool(h*mask)/count.clamp_min(1.)
        for block in self.blocks:
            z = block(z, active)
        z = self.project(z)
        # Extend the final centre through padding for consistent interpolation.
        last = active.sum(1, dtype=torch.int32)-1
        last = torch.maximum(last, torch.zeros_like(last))
        z = torch.where(active, z, z.gather(1, last[:, :, None].expand(-1, 1, z.size(2)).long()))
        up = F.interpolate(z.transpose(1, 2), scale_factor=stride, mode="linear", align_corners=False)
        return up.transpose(1, 2)[:, :h.size(1)]*mask


class PhoneTiming(nn.Module):
    def __init__(self, size, width, stress=False):
        super().__init__()
        self.features = WIDTH+(STRESS_WIDTH if stress else 0)
        self.embed = nn.Embedding(size, 32)
        self.encode = nn.Sequential(nn.Linear(165+self.features, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.LayerNorm(width))
        self.duration = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def phones(self, x):
        if hasattr(self, "coda_mask"):
            from reading_vowel import mask_coda
            x = mask_coda(x, self.coda_mask)
        phones = self.embed(x[..., :5].long()).flatten(-2)
        if hasattr(self, "vowel"):
            phones = self.vowel(phones, x)
        if hasattr(self, "plain_stop"):
            phones = self.plain_stop(phones, x)
        h = self.encode(torch.cat((phones, x[..., 5:10+self.features]), -1))
        return h, self.duration(h).squeeze(-1)


class Melody(PhoneTiming):
    def __init__(self, size, width, attention, stress, phrase):
        super().__init__(size, width, stress)
        self.clock = nn.Linear(2, width)
        self.front = nn.ModuleList(Residual(width, d) for d in (1, 2, 4, 8))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True) if attention else None
        self.prosody = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.phrase = PhraseContext(width) if phrase else None

    def analyze(self, x, valid):
        h, duration = self.phones(x)
        mask = valid.unsqueeze(-1)
        h = (h+self.clock(x[..., -2:]))*mask
        for block in self.front:
            h = block(h, mask)
        if self.attention:
            h = h+self.attention(h, h, h, key_padding_mask=~valid, need_weights=False)[0]
        if self.phrase is not None:
            h = h+self.phrase(h, mask)
        return h, duration, self.prosody(h).float().unbind(-1)


class Reading(Melody):
    def __init__(self, size, width=192, attention=True, pitch_bins=False, stress=False, phrase=False):
        # Preserve the initialization order of earlier acoustic runs.
        super().__init__(size, width, attention, stress, False)
        self.pitch_bins = pitch_bins
        self.condition = nn.Linear(67 if pitch_bins else 3, width)
        self.back = nn.ModuleList(Residual(width, d) for d in (1, 2, 4, 2, 1))
        self.mel = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 80))

        self.phrase = PhraseContext(width) if phrase else None

    def forward(self, x, valid, teacher=None, *, pitch_only=False):
        mask = valid.unsqueeze(-1)
        h, duration, (pitch, voice, energy) = self.analyze(x, valid)
        if hasattr(self, "pitch_sources"):
            contours = [source.analyze(x, valid)[2][0] for source in self.pitch_sources]
            pitch = torch.stack(contours).mean(0)
            if self.clause_mix:
                from reading_melody import clause_pitch
                local = clause_pitch(self.pitch_sources, x, valid)
                pitch = torch.lerp(pitch, local, self.clause_mix)
            if hasattr(self, "band_gain"):
                from reading_melody import bands
                shift = bands(pitch, voice.sigmoid()*valid) @ self.band_gain[:, None]
                pitch = pitch+shift.squeeze(-1)
            if self.pitch_gain != 1:
                weights = voice.sigmoid()*valid
                center = (pitch*weights).sum(1, keepdim=True)/weights.sum(1, keepdim=True).clamp_min(1)
                pitch = center+self.pitch_gain*(pitch-center)
        if hasattr(self, "questions") and x.size(-1) > 12+self.features:
            from reading_questions import adjust
            pitch = adjust(x, valid, pitch, voice, self.questions)
        if hasattr(self, "prominence"):
            pitch = pitch+x[..., -3]
        prob = voice.sigmoid()
        if hasattr(self, "accent"):
            pitch = self.accent(x, valid, pitch, prob, energy)
        if hasattr(self, "response"):
            from reading_response import adjust as adjust_response
            pitch = adjust_response(self.response, pitch, prob, valid)
        if pitch_only:
            return pitch, voice
        control = torch.stack((pitch*prob, prob, energy), -1)
        if teacher is not None:
            # Drop all target prosody for half the clauses. Inference always predicts it.
            use = torch.rand(len(h), 1, 1, device=h.device) < .5
            control = torch.where(use, teacher, control)
        if self.pitch_bins:
            centres = torch.linspace(-3.6, 3.6, 64, device=h.device)
            prob = control[..., 1:2]
            position = control[..., :1]/prob.clamp_min(.05)
            if getattr(self, "hold_top_bin", False):
                # Preserve the top conditioning band beyond its centre.
                position = position.clamp_max(3.6)
            bands = torch.exp(-.5*((position-centres)/.14).square())
            control = torch.cat([control, 4*prob*bands], -1)
        h = (h+self.condition(control))*mask
        for block in self.back:
            h = block(h, mask)
        mel = self.mel(h).float()*2-6
        if hasattr(self, "acoustic"):
            corrected = self.acoustic(self.mel[0](h), mel, valid)
            if getattr(self, "acoustic_shape", None):
                from reading_codec import shape_correction
                corrected = mel+shape_correction(corrected-mel, voice, self.acoustic_shape)
            if hasattr(self, "release_ids"):
                from reading_codec import release_gate
                gate = release_gate(x, valid, self.release_ids, self.release_silence)
                corrected = torch.lerp(mel, corrected, gate)
            mel = corrected
        if hasattr(self, "detail"):
            mel = self.detail(mel, valid)
        if hasattr(self, "colour"):
            mel = self.colour(mel)
        if hasattr(self, "dynamics"):
            mel = self.dynamics(mel, x)
        if hasattr(self, "levels"):
            mel = self.levels(mel, x, valid)
        if hasattr(self, "flow"):
            mel = self.flow.sample(mel, valid, self.flow_scale,
                                   prosody=torch.stack((pitch, voice.sigmoid()), -1))
        if hasattr(self, "style_tilt"):
            # Ramp up between approx. 1 and 2 kHz on the Slaney mel scale.
            ramp = ((torch.arange(80, device=x.device)-26)/18).clamp(0, 1)
            mel = mel+x[..., -4:-3]*ramp*(math.log(10)/20)
        if hasattr(self, "upper"):
            mel = self.upper(mel, pitch, voice)
        return mel, duration.float(), pitch, voice, energy


def movement(pitch, target, voiced):
    """Compare local melodic intervals within voiced regions at multiple scales."""
    error = pitch-target
    terms = []
    for lag in (4, 12, 32, 64):
        if lag >= error.size(1):
            continue
        pair = voiced[:, lag:]*voiced[:, :-lag]
        delta = error[:, lag:]-error[:, :-lag]
        terms.append((delta.abs()*pair).sum()/pair.sum().clamp_min(1))
    return sum(terms)/max(1, len(terms))


def loss(net, inputs, targets, ids, contour=False, intervals=False):
    valid = ids >= 0
    rows = inputs[ids].float().masked_fill(~valid[..., None], 0)
    target = targets[ids].float()
    f0 = rows[..., -1]
    voiced = (f0 > 0).float()
    tone = (f0.clamp_min(1)/194).log()*5*voiced
    power = (target.logsumexp(-1)-1)/2
    teacher = torch.stack((tone, voiced, power), -1) if net.training else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel, dur, pitch, voice, energy = net(rows[..., :-1], valid, teacher)
    def mean(cost, weight=valid):
        return (cost*weight).sum()/weight.sum().clamp_min(1)
    clock = rows[..., -3]
    # Every phone gets one vote for duration regardless of its alignment length.
    timing = mean(F.smooth_l1_loss(dur, clock, reduction="none"), (-clock).exp()*valid)
    pitch_loss = mean((pitch-tone).abs(), voiced*valid)
    if contour:
        # Match total predicted time and voiced pitch spread within each intact clause.
        ratio = ((dur-clock).clamp(-3, 2).exp()*valid).sum(1)/valid.sum(1)
        timing = timing+.25*(ratio-1).abs().mean()
        def spread(z):
            count = voiced.sum(1).clamp_min(1)
            centre = (z*voiced).sum(1)/count
            return ((((z-centre[:, None]).square()*voiced).sum(1)/count)+1e-4).sqrt()
        pitch_loss = pitch_loss+.45*(spread(pitch)-spread(tone)).abs().mean()
    if intervals:
        pitch_loss = pitch_loss+movement(pitch, tone, voiced)
    delta = mel-target
    detail = mean(delta.diff(dim=1).abs().mean(2), valid[:, 1:])
    return torch.stack([mean(delta.abs().mean(2)), detail, timing,
                        pitch_loss,
                        mean(F.binary_cross_entropy_with_logits(voice, voiced, reduction="none")),
                        mean((energy-power).abs())])


def train(data, output, steps, width, attention, seed, warm=None, pitch_bins=False, contour=False, stress=False, intervals=False, phrase=False):
    vocab, x, mel, train_set, val_set = data
    torch.manual_seed(seed)
    net = Reading(len(vocab)+1, width, attention, pitch_bins, stress, phrase).cuda()
    side_state = {}
    if warm:
        initial = torch.load(warm, weights_only=True, map_location="cuda")
        if initial["vocab"] != vocab or initial["attention"] != attention:
            raise ValueError("Vocabulary mismatch")
        if "pitch_sources" in initial:
            raise ValueError("Use tools/adapt_melody.py for external pitch sources")
        if stress and not initial.get("stress"):
            if "timing" in initial:
                raise ValueError("Rebuild the external timing predictor with matching stress inputs")
            # Preserve every old prediction at the start of the paired comparison.
            initial["net"]["encode.0.weight"] = F.pad(initial["net"]["encode.0.weight"], (0, STRESS_WIDTH))
        if phrase and not initial.get("phrase"):
            initial["net"].update({"phrase."+k:v for k,v in net.phrase.state_dict().items()})
        net.load_state_dict(initial["net"])
        fields = ("timing", "gaps", "gap_marks", "gap_seed", "pronunciations", "breaks",
                  "break_threshold", "break_seconds", "air", "air_seed", "air_step",
                  "inhale", "inhale_mix", "inhale_step", "inhale_seed")
        side_state = {k:initial[k] for k in fields if k in initial}
    opt = torch.optim.AdamW(net.parameters(), lr=.0003 if warm else .001, fused=True)
    weights = torch.tensor([1., .35, .6, .2, .15, .25], device="cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00008)
    torch.manual_seed(320)
    rng = np.random.default_rng(320)
    validation = [val_set.sample(4096, rng) for _ in range(12)]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    print(output.stem, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    best = float("inf")
    start = time.monotonic()
    for step in range(1, steps+1):
        opt.zero_grad(set_to_none=True)
        costs = loss(net, x, mel, train_set.sample(4096, rng), contour, intervals)
        (costs @ weights).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
        if step in (1, 50, steps) or step%250 == 0:
            net.eval()
            with torch.no_grad():
                score = torch.stack([loss(net, x, mel, ids) for ids in validation]).mean(0)
            net.train()
            value = float(score @ weights)
            if not np.isfinite(value):
                raise ValueError("Invalid validation loss")
            if value < best:
                best = value
                temp = output.with_suffix(".tmp")
                torch.save(dict(kind="reading", net=net.state_dict(), vocab=vocab,
                                width=width, attention=attention, seed=seed, step=step, pitch_bins=pitch_bins,
                                validation=score.tolist(), intervals=intervals, contour=contour, clauses=True, stress=stress, phrase=phrase, **side_state), temp)
                temp.replace(output)
            print(output.stem, step, np.round(score.tolist(), 4), round(time.monotonic()-start, 2),
                  "s", round(torch.cuda.max_memory_allocated()/2**20), "MiB", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, default=192)
    cli.add_argument("--steps", type=int, default=1500)
    cli.add_argument("--seed", type=int, default=320)
    cli.add_argument("--sentences", action="store_true")
    cli.add_argument("--phrase", action="store_true")
    cli.add_argument("--intervals", action="store_true")
    cli.add_argument("--contour", action="store_true")
    cli.add_argument("--stress", type=Path)
    cli.add_argument("--pitch-bins", action="store_true")
    cli.add_argument("--warm", type=Path)
    cli.add_argument("--arch", choices=["both", "attention", "local"], default="both")
    args = cli.parse_args()
    if args.steps <= 0 or args.width < 16 or args.width%4:
        cli.error("Provide positive steps and a width divisible by four")
    args.output.mkdir()
    torch.set_float32_matmul_precision("high")
    w = args.work
    import lexical_stress
    positions = lexical_stress.load(args.stress) if args.stress else None
    data = load(w/"control-all", w/"clause-units.json", "cuda", VALID, w/"mel22", positions, args.sentences)
    for arch in ("attention", "local"):
        if args.arch in (arch, "both"):
            train(data, args.output/(arch+".pt"), args.steps, args.width,
                  arch == "attention", args.seed, args.warm, args.pitch_bins, args.contour, bool(args.stress), args.intervals, args.phrase)
