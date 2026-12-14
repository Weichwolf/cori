# SPDX-License-Identifier: GPL-3.0-only
"""Single-reader duration, pitch, energy and mel prediction from complete clauses."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from inference.frontend.clauses import WIDTH, STRESS_WIDTH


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
            from inference.models.reading_vowel import mask_coda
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

    def forward(self, x, valid, teacher=None, *, pitch_only=False, force_teacher=False):
        mask = valid.unsqueeze(-1)
        h, duration, (pitch, voice, energy) = self.analyze(x, valid)
        if hasattr(self, "pitch_sources"):
            contours = [source.analyze(x, valid)[2][0] for source in self.pitch_sources]
            pitch = torch.stack(contours).mean(0)
            if self.clause_mix:
                from inference.models.reading_melody import clause_pitch
                local = clause_pitch(self.pitch_sources, x, valid)
                pitch = torch.lerp(pitch, local, self.clause_mix)
            if hasattr(self, "band_gain"):
                from inference.models.reading_melody import bands
                shift = bands(pitch, voice.sigmoid()*valid) @ self.band_gain[:, None]
                pitch = pitch+shift.squeeze(-1)
            if self.pitch_gain != 1:
                weights = voice.sigmoid()*valid
                center = (pitch*weights).sum(1, keepdim=True)/weights.sum(1, keepdim=True).clamp_min(1)
                pitch = center+self.pitch_gain*(pitch-center)
        if hasattr(self, "questions") and x.size(-1) > 12+self.features:
            from inference.models.reading_questions import adjust
            pitch = adjust(x, valid, pitch, voice, self.questions)
        if hasattr(self, "prominence"):
            pitch = pitch+x[..., -3]
        prob = voice.sigmoid()
        if hasattr(self, "accent"):
            pitch = self.accent(x, valid, pitch, prob, energy)
        if hasattr(self, "response"):
            from inference.models.reading_response import adjust as adjust_response
            pitch = adjust_response(self.response, pitch, prob, valid)
        if hasattr(self, "joint_acoustics"):
            joint, pitch, voice, energy = self.joint_acoustics.analyze(h, mask, pitch, voice, energy)
            prob = voice.sigmoid()
        if pitch_only:
            return pitch, voice
        control = torch.stack((pitch*prob, prob, energy), -1)
        if teacher is not None and force_teacher:
            control = teacher
        elif teacher is not None:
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
        if hasattr(self, "decoder_mel_scales"):
            h, _, _ = self.decoder_mel_scales.conditioned(h, self.mel(h).float()*2-6, x, valid)
        mel = self.decode_mel(h, x, valid, pitch, voice)
        if hasattr(self, "joint_acoustics"):
            mel = self.joint_acoustics(joint, mask, mel)
        return mel, duration.float(), pitch, voice, energy

    def decode_mel(self, h, x, valid, pitch, voice):
        mask = valid.unsqueeze(-1)
        if hasattr(self, "acoustic_context"):
            h = self.acoustic_context(h, x, valid)
        for block in self.back:
            h = block(h, mask)
        mel = self.mel(h).float()*2-6
        if hasattr(self, "acoustic"):
            corrected = self.acoustic(self.mel[0](h), mel, valid)
            if getattr(self, "acoustic_shape", None):
                from inference.models.reading_codec import shape_correction
                corrected = mel+shape_correction(corrected-mel, voice, self.acoustic_shape)
            if hasattr(self, "release_ids"):
                from inference.models.reading_codec import release_gate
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
        if hasattr(self, "flow") and self.flow.context is None:
            mel = self.flow.sample(mel, valid, self.flow_scale,
                                   prosody=torch.stack((pitch, voice.sigmoid()), -1))
        if hasattr(self, "style_tilt"):
            # Ramp up between approx. 1 and 2 kHz on the Slaney mel scale.
            ramp = ((torch.arange(80, device=x.device)-26)/18).clamp(0, 1)
            mel = mel+x[..., -4:-3]*ramp*(math.log(10)/20)
        if hasattr(self, "upper"):
            mel = self.upper(mel, pitch, voice)
        if hasattr(self, "mel_scales"):
            mel = self.mel_scales(h, mel, x, valid)
        if hasattr(self, "spectral_context"):
            mel = self.spectral_context(h, mel, valid, x[..., 2], voice)
        if hasattr(self, "flow") and self.flow.context is not None:
            active = valid & (x[..., 2] != self.flow_silence)
            mel = self.flow.sample(mel, active, self.flow_scale, self.flow_integration,
                                   prosody=torch.stack((pitch, voice.sigmoid()), -1), hidden=h)
        return mel
