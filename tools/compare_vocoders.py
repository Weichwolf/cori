#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare 8 kHz mel decoders with Cori on fixed acoustic predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import wavfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cadence_data import WORK, sample
from tools.listening_pairs import normalize
from tools.rhythm_metrics import metrics
from tools.vocoder_reconstruction import inventory, load
from tools.voice_colour import analyse, metrics as reconstruction_metrics, setup
from tools.vocoder_resolution import kind, hnr
from tools.inflection_ceiling import track
from cori import frame_inputs, load_network, read_lexicon
from control_synth import write_pcm
from reading_air import blend, texture
from reading_relative import envelope
from vocoder import RATE, STEP
from tools.modern_readings import novel

BIG_WEIGHTS = "5011c15a31a8d04fb511c1813ef4b0c2fcc0c48043f3952ce06a3b65201a5aaa"
VOCOS_WEIGHTS = "0af7b6f4b153819ada44a917135acf33944cdbb70cde0701eda3d100153799c7"
MODES = ("hifi", "big", "vocos")


def checked(path, digest):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint at {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def open_big(folder):
    sys.path.append(str(folder/"deps"))
    sys.path.append(str(folder/"code"))
    from bigvgan import BigVGAN, load_hparams_from_json
    cfg = load_hparams_from_json(folder/"config.json")
    if (cfg.sampling_rate, cfg.hop_size, cfg.num_mels, cfg.n_fft, cfg.win_size,
            cfg.fmin, cfg.fmax) != (RATE, STEP, 80, 1024, 1024, 0, 8000):
        raise ValueError("Unexpected BigVGAN mel layout")
    network = BigVGAN(cfg, use_cuda_kernel=False)
    raw = checked(folder/"bigvgan_generator.pt", BIG_WEIGHTS)
    network.load_state_dict(raw["generator"])
    network.remove_weight_norm()
    return network.cuda().eval(), cfg


def open_vocos(base):
    sys.path.append(str(base/"minimal"))
    from minimal_vocoders.vocos import Vocos
    from minimal_vocoders.common import read_yaml
    cfg = Vocos.parse_config(read_yaml(base/"vocos/config.yaml"))
    if (cfg["sampling_rate"], cfg["hop_size"], cfg["num_mels"], cfg["n_fft"],
            cfg["fmax"], cfg["mel_scale"], cfg["center"], cfg["head_center"]) != (
                RATE, STEP, 80, 1024, 8000, "slaney", False, False):
        raise ValueError("Unexpected Vocos feature format")
    model = Vocos(cfg)
    data = checked(base/"vocos/pytorch_model.bin", VOCOS_WEIGHTS)
    model.load_state_dict(model.convert_state_dict(data), strict=True)
    return model.cuda().eval()


def move_centres(mel):
    """Interpolate the frame-zero convention onto half-hop-centred frames."""
    return (mel+torch.cat([mel[:, 1:], mel[:, -1:]], dim=1))*.5


def native_wave(model, frames):
    result = model(frames.transpose(1, 2))
    if result.ndim == 3:
        result = result[:, 0]
    if result.shape[1] != frames.shape[1]*STEP:
        raise ValueError("Unexpected decoder sample count")
    return result


@torch.inference_mode()
def decode_text(root, data, state, decoders):
    root.mkdir()
    for mode in MODES:
        (root/mode).mkdir()
    net = load_network(state).cuda()
    lexicon = read_lexicon(WORK/"hard20/pronunciation.dict")
    speed = {m: 0. for m in MODES}
    length = 0.
    for key, text in data:
        frames = frame_inputs(net, text, lexicon, state)
        x = frames.cuda()
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        mel = net(x, valid)[0]
        air = texture(net, text, x, mel)
        gain = envelope(text, frames, state["relative"])
        length += x.shape[1]*STEP/RATE
        for mode in MODES:
            folder = root/mode
            torch.cuda.synchronize()
            start = time.monotonic()
            audio = decoders[mode](mel)
            torch.cuda.synchronize()
            speed[mode] += time.monotonic()-start
            result = blend(audio, air)[0].cpu()
            if gain is not None:
                result *= gain
            write_pcm(result.numpy(), folder/(key+".wav"), RATE)
            np.save(folder/(key+".npy"), frames[0].numpy())
            np.save(folder/(key+".gain.npy"), np.ones(len(result), np.float32)
                    if gain is None else gain.numpy())
    print("GPU no-compile decoder RTF", {m:round(t/length, 4) for m,t in speed.items()}, flush=True)


def pairs(root, data, modes):
    """Write level-matched examples as individual waves and an anonymous pair."""
    import random
    rng = random.Random(829191)
    folder = root/("pairs-"+modes[1])
    folder.mkdir()
    order = {}
    for key, _ in data:
        labels = list(modes)
        rng.shuffle(labels)
        order[key] = labels
        x, y = [normalize(root/m/(key+".wav")) for m in labels]
        audio = np.r_[x, np.zeros(RATE//2), y]
        wavfile.write(folder/(key+".wav"), RATE, (30000*audio/abs(audio).max()).astype(np.int16))
    (folder/"key.json").write_text(json.dumps(order, indent=2))


@torch.inference_mode()
def reconstruction(root, engine, network, vocos, cfg):
    from meldataset import mel_spectrogram
    from librosa.filters import mel as filterbank
    hifi, win, bank = engine
    native_bank = torch.from_numpy(filterbank(sr=RATE, n_fft=cfg.n_fft, n_mels=cfg.num_mels, fmax=cfg.fmax)).cuda().T
    torch.testing.assert_close(native_bank, bank, atol=1e-7, rtol=1e-5)
    root.mkdir()
    totals = {}
    detailed = {}
    selected = inventory()[1][:20]
    provenance = {key: (name, part[0][0]) for key, name, part in selected}
    for n, (key, wave, x) in enumerate(load(selected)):
        x = x[None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device="cuda")
        mask[:, :3] = mask[:, -3:] = False
        native = mel_spectrogram(wave[None], cfg.n_fft, cfg.num_mels, RATE, STEP, cfg.win_size,
                                 cfg.fmin, cfg.fmax)
        audio = {"hifi":hifi(x), "big":native_wave(network, move_centres(x)),
                 "vocos":native_wave(vocos, move_centres(x)),
                 "big-native":native_wave(network, native.transpose(1, 2)),
                 "vocos-native":native_wave(vocos, native.transpose(1, 2))}
        clip, begin = provenance[key]
        times = np.arange(x.shape[1])*STEP/RATE
        with np.load(WORK/"dash-joins/control-all"/(clip+".npz")) as d:
            j = (begin+np.floor(times*100+1e-6).astype(int)).clip(max=len(d["idx"])-1)
            phone = d["labels"][d["idx"][j]]
        groups = np.array([kind(p) for p in phone])
        reference_audio = wave.cpu().numpy()
        reference_hz = track(reference_audio, RATE, times, 620)
        reference_hnr = hnr(reference_audio, times)
        speech = (phone != "#") & mask[0].cpu().numpy()
        active = speech & (x[0].amax(-1).cpu().numpy() > -4.5)
        voiced = active & (groups == "vowel") & (reference_hz > 0)
        rich = voiced & (reference_hnr >= 10)
        for name, y in audio.items():
            spectrum = analyse(y, win, bank)
            measure = reconstruction_metrics(spectrum, x, mask)
            totals.setdefault(name, []).append(measure[0].cpu().numpy())
            delta = (spectrum[0]-x[0]).cpu().numpy()
            delta -= delta[active].mean()
            sample = y[0].cpu().numpy()
            pitch = track(sample, RATE, times, 620)
            strength = hnr(sample, times)
            ok = rich & np.isfinite(strength)
            hit = (abs(1200*np.log2(pitch[voiced].clip(min=1)/reference_hz[voiced])) <= 100).sum()
            sample_power = (sample.reshape(-1, STEP)**2).mean(1)
            quiet = (phone == "#") & mask[0].cpu().numpy()
            power = (10*np.log10((sample_power[quiet].mean()+1e-12)/(sample_power[speech].mean()+1e-12))
                     if quiet.any() else np.nan)
            errors = [abs(delta[active & (groups == g)]).mean(1)*8.68589
                      for g in ("vowel", "fricative", "stop")]
            detailed.setdefault(name, []).append(([e.sum() for e in errors], [len(e) for e in errors],
                                                   int(hit), int(voiced.sum()),
                                                   abs(strength[ok]-reference_hnr[ok]).sum(),
                                                   int(ok.sum()), power))
            if n < 4:
                write_pcm(y[0].cpu().numpy(), root/(key+"-"+name+".wav"), RATE)
        if n < 4:
            write_pcm(wave.cpu().numpy(), root/(key+"-original.wav"), RATE)
    print("training-chapter reconstruction", {k:(np.mean(v,0)*8.68589).round(3).tolist()
                                                 for k,v in totals.items()}, flush=True)
    for name, rows in detailed.items():
        error, count, hits, voiced, h, h_count, power = zip(*rows)
        print(name, "vowel / fricative / stop dB", (np.sum(error, 0)/np.sum(count, 0)).round(3),
              "F0 hits", sum(hits), "/", sum(voiced),
              "HNR MAE", round(sum(h)/sum(h_count), 3), "speech-relative pause power dB",
              round(float(np.nanmedian(power)), 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--replay-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir()
    model_root = args.model.resolve()
    network, cfg = open_big(model_root/"big8")
    vocos = open_vocos(model_root)
    engine = setup()
    decoders = {"hifi": engine[0], "big": lambda x: native_wave(network, move_centres(x)),
                "vocos": lambda x: native_wave(vocos, move_centres(x))}
    if args.replay_only:
        reconstruction(args.output/"reconstruction", engine, network, vocos, cfg)
        cli.exit()
    state = torch.load(WORK/"inverted/attention.pt", weights_only=True, map_location="cpu")
    modern = json.loads(Path("protocol/modern-vocoder-reconstruction.json").read_text())["cases"]
    novel(modern, WORK/"dash-joins/four-books/clips.json")
    decode_text(args.output/"new", modern, state, decoders)
    for candidate in ("big", "vocos"):
        pairs(args.output/"new", modern, ("hifi", candidate))
    reconstruction(args.output/"reconstruction", engine, network, vocos, cfg)
    dev = sample(False)
    decode_text(args.output/"dev", [(key, row[2]) for key, row in dev.items()], state, decoders)
    metrics(args.output/"dev", MODES, False)
    from tools.repeat_harmonics import report
    report(args.output/"dev", False)
