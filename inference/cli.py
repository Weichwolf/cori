#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Play Cori’s neural British English speech or export it as WAV."""

import argparse
from functools import lru_cache
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
from inference.readers import DEFAULT, HIFI, TIMING, DIALOGUE, SELECTED
from inference.frontend.ordinals import expand_ordinals
from inference.frontend.reader_entries import READINGS
from inference.frontend.text import SILENCE, WORD, chunks
from inference.models.neural_controller import Controller
from inference.models.neural_wave import NEURAL
from inference.models.control_frames import context, expand
from inference.playback.wav import write_pcm
from inference.frontend.lexicon import extend_uk, read_lexicon, TITLE_PERIOD

import numpy as np
import torch

FALLBACK = {"e": "ɛ", "aɪ": "aj", "aʊ": "aw", "eɪ": "ej", "ɔɪ": "ɔj",
            "əʊ": "əw", "ɔː": "ɒː", "uː": "ʉː", "u": "ʉ", "r": "ɹ", "g": "ɡ",
            "æ": "a", "ɑːɹ": "ɑː", "aː": "ɑː", "ɜːɹ": "ɜː"}
# The UK alignment dictionary loses the final diphthong in these entries.
# Match its specific entries so custom pronunciations still take precedence.
DIPHTHONGS = {
    "railway": (("ɹ", "ej", "l", "w", "iː"), ("ɹ", "ej", "l", "w", "ej")),
    "reply": (("ɹ", "ɛ", "p", "l", "i"), ("ɹ", "ɪ", "p", "l", "aj")),
    "cafe": (("k", "a", "f", "i"), ("k", "a", "f", "ej")),
    "cafes": (("k", "ɑ", "f", "ɛ", "s"), ("k", "a", "f", "ej", "z")),
    "ballet": (("b", "a", "l", "i"), ("b", "a", "l", "ej")),
}
# The alignment lexicon favours dental stops here. Its normalizer merges
# them into /t/, including the whole thank/tank contrast.
DENTALS = {
    word: (("t", *rest), ("θ", *rest)) for word, rest in {
        "thank": ("a", "ŋ", "k"), "thanks": ("a", "ŋ", "k", "s"),
        "themes": ("iː", "m", "z"), "thieves": ("iː", "v", "z"),
        "theory": ("ɪ", "ɹ", "i"), "theories": ("ɪ", "ɹ", "i", "z"),
        "theorem": ("ɪ", "ɹ", "ə", "m"), "theorists": ("ɪ", "ɹ", "ɪ", "s", "t", "s"),
    }.items()
}
# Normalizing the UK lexicon removes the glide in vʲ and fʲ before /ʉː/.
GLIDES = {
    "few": ("f", "ʉː"),
    "fewer": ("f", "ʉː", "ə"),
    "fewest": ("f", "ʉː", "ɪ", "s", "t"),
}
for prefix, phones in [("", ()), ("re", ("ɹ", "ɪ")), ("inter", ("ɪ", "n", "t", "ə"))]:
    for ending, tail in {"": (), "s": ("z",), "ed": ("d",), "ing": ("ɪ", "ŋ"),
                         "er": ("ə",), "ers": ("ə", "z")}.items():
        GLIDES[prefix+"view"+ending] = (*phones, "v", "ʉː", *tail)
# The highest-weight alignment forms reduce final /θ/ to a stop. The
# reader checkpoint restores the glide in twelfth but retains the stop.
ORDINAL_STOPS = {
    "fifth": ("f", "ɪ", "f", "t"),
    "ninth": ("n", "aj", "n", "t"),
    "tenth": ("t", "ɛ", "n", "t"),
    "twelfth": ("t", "w", "ɛ", "l", "f", "t"),
}
LEXICON_REPAIRS = {
    "april": (("ej", "p", "ə", "l"), ("ej", "p", "ɹ", "ɪ", "l")),
    **DENTALS,
    **DIPHTHONGS,
    "reuben": (("ɹ", "iː", "j", "ʉː", "b", "ɛ", "n"), ("ɹ", "ʉː", "b", "ə", "n")),
}
# The UK dictionary defaults to reduced vowels for these noun readings.
DETERMINERS = {"a", "an", "the", "no", "any", "every", "some", "this", "that"}
NOUN_VOWELS = {
    "prospect": (("p", "ɹ", "ə", "s", "p", "ɛ", "k", "t"), 2, "ɒ"),
    "refund": (("ɹ", "ɪ", "f", "ʌ", "n", "d"), 1, "iː"),
}
WORK = ROOT/"local/cori-speech"
READERS = (*SELECTED, "attention", "local")
VITS = "vits-piper"
CHOICES = (*READERS, VITS, *NEURAL)


@lru_cache(maxsize=2)
def _base_vocoder(device, path):
    from inference.models.vocoder import Vocoder
    return Vocoder(device, path)


def base_vocoder(device):
    from inference.backends.reading_graphs import asset
    from inference.models.vocoder import CHECKPOINT
    return _base_vocoder(device, asset("generator.ckpt", CHECKPOINT))


@lru_cache(maxsize=1)
def vocos_decoder(device):
    from inference.models.vocos_decoder import VocosDecoder
    return VocosDecoder(device)


def vocoder(device, state=None):
    if state is not None and state.get("vocoder") == "vocos":
        if "generator" in state:
            raise ValueError("The checkpoint has adapted HiFi-GAN layers. Use --vocoder hifi.")
        decoder = vocos_decoder(device)
        if "vocos_projection" in state:
            decoder = decoder.adapted(state["vocos_projection"], state.get("vocos_tail"))
        if "vocos_input_adapter" in state:
            decoder = decoder.corrected(state["vocos_input_adapter"])
        return decoder
    decoder = base_vocoder(device)
    if state is not None and "generator" in state:
        return decoder.adapted(state["generator"])
    return decoder


def pronounce(text, lexicon, vocab, clauses=False, stress=None, variants=None, breaks=None, roles=None, forms=None):
    text = TITLE_PERIOD.sub(r"\1", chunks(text)) if clauses else chunks(text)
    words = set(WORD.findall(text))
    if not words:
        raise ValueError("Expected British English text")
    # The alignment dictionary lists /sajd/ for the past tense of say.
    if "said" in words:
        lexicon["said"] = ("s", "ɛ", "d")
    # The dictionary changes the vowel of "open" in the prefixed forms.
    for word in words.intersection({"reopen", "reopened", "reopens", "reopening"}):
        if lexicon.get(word, ())[:3] == ("ɹ", "iː", "ɒ") and word[2:] in lexicon:
            lexicon[word] = ("ɹ", "iː")+lexicon[word[2:]]
    missing = sorted(words-lexicon.keys())
    if missing:
        extend_uk(lexicon, missing)
    ties = getattr(lexicon, "reader_ties", {}) if clauses else {}
    labels, onset, pauses = [SILENCE], [0], {0: 6}
    word_index = 0
    tokens = re.findall(WORD.pattern+r"|[.,;!?:]+", text)
    choices = roles(tokens) if roles is not None and not words.isdisjoint(roles.targets) else {}
    if forms is not None:
        from collections import ChainMap
        choices.update(forms(tokens, ChainMap(variants or {}, lexicon)))
    for index, token in enumerate(tokens):
        if not WORD.fullmatch(token):
            if labels[-1] != SILENCE:
                pauses[len(labels)] = 38 if set(token) & set(".?!") else 19
                labels.append(SILENCE)
                onset.append(0)
            continue
        if breaks and word_index in breaks:
            labels.append(SILENCE)
            onset.append(0)
        phones = choices.get(word_index, (variants or {}).get(token, lexicon[token]))
        entry = ties.get(token) or READINGS.get(token)
        if clauses and entry and token not in (variants or {}) and word_index not in choices:
            original, preferred = entry
            if phones == original and all(p in vocab for p in preferred):
                phones = preferred
        # Keep the same stem vowel and unstressed ending as "answer".
        if (clauses and token == "answered" and phones == ("a", "n", "s", "ɜː", "d")
                and lexicon.get("answer") == ("ɑː", "n", "s", "ə")
                and "ɑː" in vocab and "ə" in vocab
                and token not in (variants or {}) and word_index not in choices):
            phones = (*lexicon["answer"], "d")
        word_index += 1
        # The UK entry for hears loses the second vowel of hear.
        if (clauses and token == "hears" and phones == ("c\u0327", "ɪ", "z") and "ə" in vocab
                and token not in (variants or {}) and word_index-1 not in choices):
            phones = (*phones[:-1], "ə", "z")
        # Resolve the tied FOOT and STRUT readings consistently with "hushed".
        if (clauses and token == "hush" and phones == ("h", "ʊ", "ʃ") and "ʌ" in vocab
                and token not in (variants or {}) and word_index-1 not in choices):
            phones = ("h", "ʌ", "ʃ")
        # The UK dictionary ties two readings of "meat", listing "me" first.
        if (clauses and token == "meat" and phones == ("m", "iː") and "t" in vocab
                and token not in (variants or {}) and word_index-1 not in choices):
            phones = (*phones, "t")
        if clauses and "θ" in vocab and phones == ORDINAL_STOPS.get(token):
            phones = (*phones[:-1], "θ")
        if clauses and token in LEXICON_REPAIRS and phones == LEXICON_REPAIRS[token][0]:
            phones = LEXICON_REPAIRS[token][1]
        if (clauses and token in GLIDES and "j" in vocab and phones == GLIDES[token]
                and token not in (variants or {}) and word_index-1 not in choices):
            vowel = phones.index("ʉː")
            phones = (*phones[:vowel], "j", *phones[vowel:])
        # Equal UK dictionary weights can put the strong ending first.
        if (clauses and token in {"affectionate", "compassionate", "proportionate"}
                and token not in (variants or {}) and word_index-1 not in choices
                and phones[-5:] == ("ʃ", "ə", "ɲ", "ej", "t")):
            phones = (*phones[:-3], "n", "ə", "t")
        if clauses and token in NOUN_VOWELS and token not in (variants or {}):
            original, position, vowel = NOUN_VOWELS[token]
            left = tokens[max(0, index-2):index]
            modified = (len(left) == 2 and left[0] in DETERMINERS and
                        (WORD.fullmatch(left[1]) if token == "prospect" else
                         left[1] in {"full", "partial", "cash", "immediate", "complete"}))
            if phones == original and left and (left[-1] in DETERMINERS or modified):
                phones = (*phones[:position], vowel, *phones[position+1:])
        # These UK entries end at the vowel and omit the final nasal.
        if clauses and token in {"travelling", "traveling", "tooting"} and phones[-1:] == ("ɪ",):
            phones = (*phones, "ŋ")
        pronunciation = []
        for raw in phones:
            label = raw if raw in vocab else FALLBACK.get(raw, raw)
            if label not in vocab and set(label) <= vocab.keys():
                pronunciation.extend(label)
            else:
                pronunciation.append(label)
        labels.extend(pronunciation)
        onset.extend([1]+[0]*(len(pronunciation)-1))
    if labels[-1] != SILENCE:
        labels.append(SILENCE)
        onset.append(0)
    pauses[len(labels)-1] = 15
    unknown = set(labels)-vocab.keys()
    if unknown:
        raise ValueError(f"Unknown phones {sorted(unknown)}")
    inputs = context(labels, onset, vocab)
    if clauses:
        from inference.frontend.clauses import attach
        inputs = np.column_stack([inputs, attach(text, onset)])
    if stress is not None:
        from inference.frontend.clauses import stress_features
        words = WORD.findall(text)
        inputs = np.column_stack([inputs, stress_features(words, labels, onset, stress)])
    return inputs, pauses


def load_network(state):
    vocab = state["vocab"]
    clauses = state.get("clauses", False)
    reading = state["kind"] == "reading"
    if reading:
        from inference.models.reading_net import Reading
        net = Reading(len(vocab)+1, state["width"], state["attention"],
                      state.get("pitch_bins", False), state.get("stress", False),
                      state.get("phrase", False))
    elif state["kind"] in NEURAL:
        net = Controller(len(vocab)+1, state["kind"], clauses, state.get("pitch_head", False))
    else:
        raise ValueError("Expected a neural speech checkpoint")
    net.load_state_dict(state["net"])
    if reading and "joint_acoustics" in state:
        from inference.models.reading_joint import JointAcoustics
        joint = state["joint_acoustics"]
        net.joint_acoustics = JointAcoustics(state["width"], joint["width"])
        net.joint_acoustics.load_state_dict(joint["weights"])
    if reading and state.get("hold_top_bin"):
        net.hold_top_bin = True
    if reading and "upper" in state:
        from inference.models.reading_upper import Upper
        if not net.pitch_bins:
            raise ValueError("Upper register requires pitch bands")
        net.hold_top_bin = True
        net.upper = Upper(**state["upper"]["args"])
        net.upper.load_state_dict(state["upper"]["weights"])
    if reading and "pitch_sources" in state:
        from inference.models.reading_melody import attach
        attach(net, state)
    if reading and "response" in state:
        from inference.models.reading_response import attach as attach_response
        attach_response(net, state["response"])
    if reading and "vowel" in state:
        from inference.models.reading_vowel import Vowel
        net.vowel = Vowel(vocab)
        net.vowel.load_state_dict(state["vowel"])
    if reading and "coda_mask" in state:
        net.coda_mask = tuple(vocab[p] for p in ("k", "aj", "t", state["coda_mask"]))
    if reading and "plain_stop" in state:
        from inference.models.reading_vowel import PlainStop
        net.plain_stop = PlainStop(vocab)
        net.plain_stop.load_state_dict(state["plain_stop"])
    if reading and "acoustic" in state:
        from inference.models.reading_codec import Acoustic
        params = state["acoustic"]
        net.acoustic = Acoustic(state["width"], params["mode"], params["width"], limit=params.get("limit"))
        net.acoustic.load_state_dict(params["weights"])
        net.acoustic_shape = params.get("shape")
        if params.get("releases"):
            net.register_buffer("release_ids", torch.tensor([vocab[p] for p in ("p", "t", "k", "b", "d", "ɡ")]))
            net.release_silence = vocab[SILENCE]
    if reading and "mel_scales" in state:
        from inference.models.reading_mel_scales import MelScales
        config = state["mel_scales"]
        net.mel_scales = MelScales(state["width"], config["width"], vocab[SILENCE],
                                   config["hierarchic"], config["limit"])
        net.mel_scales.load_state_dict(config["weights"])
    if reading and "decoder_mel_scales" in state:
        from inference.models.reading_mel_scales import DecoderMelScales
        config = state["decoder_mel_scales"]
        net.decoder_mel_scales = DecoderMelScales(state["width"], config["width"], vocab[SILENCE],
                                                  config["hierarchic"], config["limit"])
        net.decoder_mel_scales.load_state_dict(config["weights"])
    if reading and "acoustic_context" in state:
        from inference.models.reading_context_decoder import AcousticContext
        config = state["acoustic_context"]
        net.acoustic_context = AcousticContext(state["width"], config["width"], config["by_phone"])
        net.acoustic_context.load_state_dict(config["weights"])
    if reading and "spectral_context" in state:
        from inference.models.reading_spectral_context import SpectralContext
        config = state["spectral_context"]
        net.spectral_context = SpectralContext(state["width"], config["width"], vocab[SILENCE])
        net.spectral_context.load_state_dict(config["weights"])
    if reading and "detail" in state:
        from inference.models.reading_detail import Detail
        net.detail = Detail(state["detail_width"])
        net.detail.load_state_dict(state["detail"])
    if reading and "colour" in state:
        from inference.models.reading_colour import Colour
        net.colour = Colour(state["colour_width"])
        net.colour.load_state_dict(state["colour"])
    if reading and "dynamics" in state:
        from inference.models.reading_dynamics import Dynamics
        net.dynamics = Dynamics(state["dynamics_lexical"])
        net.dynamics.load_state_dict(state["dynamics"])
    if reading and "levels" in state:
        from inference.models.reading_levels import Levels
        net.levels = Levels(**state["level_params"])
        net.levels.load_state_dict(state["levels"])
    if reading and "flow" in state:
        from inference.models.reading_flow import Flow
        context = state["width"] if state.get("flow_context") else 0
        net.flow = Flow(state["flow_width"], bool(state.get("flow_pitch")),
                        state.get("flow_protect", False), channels=context, direct=state.get("flow_direct", False))
        net.flow.load_state_dict(state["flow"])
        net.flow_scale = state["flow_scale"]
        net.flow_integration = state.get("flow_integration", 8)
        net.flow_silence = vocab[SILENCE] if context else None
    if reading and "roles" in state:
        from inference.models.reading_context import Context
        net.roles = Context(state["roles"])
    if reading and "forms" in state:
        from inference.models.reading_forms import Forms
        net.forms = Forms(state["forms"])
    if "nucleus" in state and ("segments" not in state or
                               state.get("prominence", {}).get("mode") != "pitch"):
        raise ValueError("Nucleus corrections require segment timing and pitch-only prominence")
    if "parallel" in state and ("style" in state or "nucleus" in state or
                                state.get("prominence", {}).get("mode") != "pitch" or
                                state.get("cadence", {}).get("scale", [0])[0]):
        raise ValueError("Parallel clauses require a fixed subsequent phone clock")
    rhythm = state.get("prominence", {}).get("rhythm")
    if rhythm and ("cadence" not in state or state["cadence"]["scale"][0] or
                   "coordination" in state["cadence"] or state["prominence"]["mode"] != "both"):
        raise ValueError("Joint rhythm requires pitch-only cadence after retiming")
    if "cadence" in state and ("nucleus" in state or
                               (not rhythm and state.get("prominence", {}).get("mode") != "pitch")):
        raise ValueError("Cadence requires pitch-only prominence and a fixed subsequent phone clock")
    if "style" in state:
        if state.get("prominence", {}).get("mode") != "pitch" or "nucleus" in state:
            raise ValueError("Style requires a fixed subsequent timing model")
        net.style_tilt = True
    if reading and "prominence" in state:
        net.prominence = True
    if reading and "accent" in state:
        from inference.models.reading_accent import Accent
        net.accent = Accent(local=state.get("local_accent", False),
                            phrase=state.get("phrase_accent", False))
        net.accent.load_state_dict(state["accent"])
    if reading and "questions" in state:
        net.register_buffer("questions", state["questions"])
    if reading and "air" in state:
        from inference.models.reading_air import Air
        net.air = Air()
        net.air.load_state_dict(state["air"])
    if reading and "inhale" in state:
        from inference.models.reading_inhale import Inhale
        net.inhale = Inhale()
        net.inhale.load_state_dict(state["inhale"])
        net.inhale_mix = state["inhale_mix"]
    if reading and "timing" in state:
        from inference.models.reading_net import PhoneTiming
        net.timing = PhoneTiming(len(vocab)+1, state["width"], state.get("stress", False))
        net.timing.load_state_dict(state["timing"])
    return net.eval()


class PhoneClock(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features):
        return self.net.phones(features)[1]


def frame_inputs(net, text, lexicon, state, streaming=False, *, inside=False, previous=None,
                 previous_inside=False, reset_history=None, clause_history=None, following="", pause_clock=None,
                 quote_history=None):
    vocab = state["vocab"]
    clauses = state.get("clauses", False)
    import inference.frontend.lexical_stress as lexical_stress
    from inference.backends.reading_graphs import asset, run
    use_stress = state.get("stress") or "accent" in state or "segments" in state or "pace" in state
    positions = lexical_stress.load(asset("stress.dict", WORK/"hard20/stress.dict")) if use_stress else None
    breaks = {}
    if "boundaries" in state:
        from inference.models.reading_boundaries import predict as predict_boundaries
        breaks = predict_boundaries(text, state["boundaries"])
    elif "breaks" in state:
        from inference.models.reading_breaks import predict_breaks
        breaks = predict_breaks(text, state["breaks"], state.get("break_threshold", .6))
    if "layout" in state.get("paragraphs", {}) and "\n" in text:
        from inference.models.reading_paragraphs import merge_layout
        merge_layout(text, state["paragraphs"]["layout"], breaks)
    features, pauses = pronounce(text, lexicon, vocab, clauses, positions,
                                 state.get("pronunciations"), breaks, getattr(net, "roles", None),
                                 getattr(net, "forms", None))
    device = next(net.parameters()).device
    dur = run("phone_clock", lambda: PhoneClock(getattr(net, "timing", net)),
              torch.tensor(features, dtype=torch.float32, device=device))
    dur = dur.cpu()
    counts = (7*dur.exp()).round().long().clamp(3, 25).numpy()
    for i, length in pauses.items():
        counts[i] = length if not clauses or i in (0, len(counts)-1) else int((7*dur[i].exp()).round().clamp(4, 100))
    if breaks:
        from inference.models.vocoder import RATE, STEP
        starts = np.flatnonzero(features[:, 7])
        for index in breaks:
            seconds = breaks[index] if "boundaries" in state else state.get("break_seconds", .21)
            counts[starts[index]-1] = round(seconds*RATE/STEP)
    if "gaps" in state:
        from inference.models.reading_gaps import durations
        from inference.frontend.clauses import MARKS
        from inference.models.vocoder import RATE, STEP
        internal = [i for i in pauses if i not in (0, len(counts)-1)]
        marks = state.get("gap_marks", MARKS)
        if state.get("tag_gaps") and ("?" in text or "!" in text):
            from inference.models.reading_dialogue import tags
            tagged = tags(text, inside)
        else:
            tagged = []
        if any(tagged):
            from inference.models.reading_gaps import boundaries
            gaps = durations(text, state["gaps"], MARKS, inside=inside)
            gaps = [ms if tag or mark in marks else None for tag, ms, (_, mark, _) in
                    zip(tagged, gaps, boundaries(text), strict=True)]
        else:
            gaps = durations(text, state["gaps"], marks, inside=inside)
        for i, ms in zip(internal, gaps, strict=True):
            if ms is not None:
                counts[i] = round(ms*RATE/(1000*STEP))
    if "paragraphs" in state and "\n" in text:
        from inference.models.reading_paragraphs import apply
        apply(text, state["paragraphs"], [i for i in pauses if i not in (0, len(counts)-1)], counts, inside)
    if streaming:
        from inference.playback.reading_stream import trailing_frames
        counts[-1] = trailing_frames(text, float(7*dur[-1].exp()), counts[0])
        if "paragraphs" in state:
            from inference.models.reading_paragraphs import lead
            counts[0] = lead(previous, text, state["paragraphs"], counts[0], previous_inside)
    if "turns" in state:
        from inference.models.reading_turns import adjust as adjust_turns
        prior = (*previous, previous_inside) if streaming and previous else None
        adjust_turns(text, inside, [i for i in pauses if i not in (0, len(counts)-1)],
                     counts, state["turns"], prior, following, streaming=streaming)
    if streaming or state.get("silence_edges"):
        # The acoustic model needs silence as the neighbour beyond a recording edge.
        # Zero is the padding index and can induce voiced tails on sustained pauses.
        neighbors = features[:, :5]
        neighbors[neighbors == 0] = vocab[SILENCE]
    if "segments" in state:
        from inference.models.reading_segments import adjust
        counts = adjust(text, features, counts, vocab[SILENCE], state["segments"],
                        state.get("segment_strength", 1.))
    if "pace" in state:
        from inference.models.reading_pace import adjust as adjust_pace
        counts = adjust_pace(text, features, counts, vocab[SILENCE], state["pace"])
    if "joins" in state and "," in text:
        from inference.models.reading_joins import adjust as adjust_joins
        internal = [i for i in pauses if i not in (0, len(counts)-1)]
        counts = adjust_joins(text, features, counts, vocab[SILENCE], internal, state["joins"])
    if "asides" in state and text.count(",") >= 2:
        from inference.models.reading_asides import adjust as adjust_asides
        internal = [i for i in pauses if i not in (0, len(counts)-1)]
        counts = adjust_asides(text, features, counts, vocab[SILENCE], internal, state["asides"])
    parallel_pitch = None
    if "parallel" in state:
        from inference.models.reading_parallel import adjust as parallel_adjust
        parallel_pitch = parallel_adjust(text, features, counts, vocab[SILENCE], state["parallel"])
    if "style" in state:
        from inference.models.reading_style import predict as predict_style, adjust as adjust_style
        rows, style = predict_style(text, state["style"], inside)
        counts, style_pitch, tilt = adjust_style(features, counts, vocab[SILENCE], rows, style)
        if "modes" in state["style"]:
            style_pitch *= state["style"]["modes"].get("pitch_gain", 1.)
    rhythm = state.get("prominence", {}).get("rhythm")
    if "cadence" in state:
        from inference.models.reading_cadence import adjust as adjust_cadence
    if "cadence" in state and not rhythm:
        counts, cadence_pitch = adjust_cadence(text, features, counts, vocab[SILENCE], state["cadence"])
    if "nucleus" in state:
        from inference.models.reading_nucleus import predict as predict_nucleus
        counts, local_pitch = predict_nucleus(text, features, counts, vocab[SILENCE], state["nucleus"])
    if "prominence" in state:
        from inference.models.reading_prominence import predict as predict_prominence
        base = None
        if state["prominence"].get("conditioned"):
            from inference.models.reading_prominence import base_features
            if not rhythm and state["prominence"]["mode"] != "pitch":
                raise ValueError("Pitch conditioning requires a fixed phone clock")
            words = np.repeat(np.cumsum(features[:, 7].astype(int))-1, counts)
            base = base_features(net, expand(features, counts), words, vocab[SILENCE])
        counts, shift = predict_prominence(text, features, counts, vocab[SILENCE], state["prominence"],
                                           inside=inside, base=base, history=clause_history)
    if "nucleus" in state:
        shift = shift+local_pitch
    if "cadence" in state:
        if rhythm:
            # Map cadence onto the final word lengths, preserving all pauses.
            counts, cadence_pitch = adjust_cadence(text, features, counts, vocab[SILENCE], state["cadence"])
        shift = shift+cadence_pitch
    if "expression" in state and ("?" in text or "!" in text):
        from inference.models.reading_expression import shift as expression_shift
        shift = shift+expression_shift(text, features, counts, vocab[SILENCE], state["expression"], inside)
    if parallel_pitch is not None:
        shift = shift+parallel_pitch
    frames = expand(features, counts)
    if "style" in state:
        frames = np.column_stack([frames[:, :-2], tilt, frames[:, -2:]])
        shift = shift+style_pitch
    if "prominence" in state:
        frames = np.column_stack([frames[:, :-2], shift.astype(np.float32), frames[:, -2:]])
    if "questions" in state and "?" in text:
        from inference.models.reading_questions import annotate
        frames = annotate(text, features, counts, frames, vocab[SILENCE])
    if "resets" in state:
        from inference.models.reading_resets import adjust as adjust_resets
        if ("prominence" not in state or "style" in state or "questions" in state
                or not state.get("relative", {}).get("reset_level")):
            raise ValueError("Sentence resets require the prominence clock and reset level envelope")
        frames = adjust_resets(net, frames, vocab[SILENCE], text, inside, state["resets"], reset_history)
    if "quote_pitch" in state:
        from inference.models.reading_quote_pitch import project
        if "prominence" not in state:
            raise ValueError("Quote pitch requires a prominence channel")
        frames = project(net, frames, text, inside, state["quote_pitch"])
    if "projection" in state:
        from inference.models.reading_upper import project
        if "prominence" not in state:
            raise ValueError("Projection requires a prominence channel")
        frames = project(net, frames, text, inside, state["projection"])
    if "inflection" in state:
        from inference.models.reading_inflection import adjust as inflect
        if "prominence" not in state:
            raise ValueError("Inflection needs a prominence channel")
        frames = inflect(net, frames, text, inside, state["inflection"])
    if "word_accents" in state:
        from inference.models.reading_word_accent import adjust as accent_words
        if "prominence" not in state or "questions" in state:
            raise ValueError("Word accents require the standard prominence channel")
        frames = accent_words(net, frames, text, vocab[SILENCE], state["word_accents"], inside=inside,
                              quote_history=quote_history)
    if pause_clock is not None:
        if any(key in state.get("word_accents", {}) for key in ("timing", "opening")):
            starts = np.flatnonzero(frames[:, -1] < -1+2/(7*np.exp(frames[:, -2])))
            counts = np.diff(np.r_[starts, len(frames)])
        pause_clock.extend((counts, [i for i in pauses if i not in (0, len(counts)-1)]))
    return torch.from_numpy(frames)[None]


@torch.inference_mode()
def predict(text, lexicon, state, *, pitch_trace=None, coreml=None):
    net = load_network(state)
    x = frame_inputs(net, text, lexicon, state)
    if state["kind"] == "reading":
        device = "cuda" if coreml is None and torch.cuda.is_available() else "cpu"
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
        if coreml is None or pitch_trace is not None:
            mel, _, pitch, voice, _ = net.to(device)(x.to(device), valid)
        if pitch_trace is not None:
            pitch_trace.update(hz=(194*(pitch[0]/5).exp()).cpu().numpy(),
                               voiced=voice[0].sigmoid().cpu().numpy())
        if coreml is not None:
            mel = coreml.acoustics(net, x, valid)
        from inference.models.reading_air import blend, texture
        decoder = coreml if coreml is not None else vocoder(device, state)
        if "excitation" in state:
            from inference.models.reading_excitation import ExcitedDecoder
            decoder = ExcitedDecoder(decoder, state["excitation"], text, mel)
        audio = blend(decoder(mel), texture(net, text, x, mel)).cpu()
        if "relative" in state:
            from inference.models.reading_relative import envelope
            gain = envelope(text, x, state["relative"])
            if gain is not None:
                audio = audio*gain
        return audio
    return net(x)[0]


def stream_audio(source, lexicon, state, *, trace=None, coreml=None, normalize=None, capture=None):
    from inference.playback.reading_stream import sentence_windows, pcm
    if state["kind"] != "reading":
        raise ValueError("Streaming requires a neural acoustic checkpoint")
    wave_pauses = None
    if "waveform_turns" in state:
        from inference.playback.reading_pauses import WaveformPauses
        if "turns" in state:
            raise ValueError("Use one sentence pause model per checkpoint")
        wave_pauses = WaveformPauses(state["waveform_turns"], trace)
        if capture is not None:
            wave_pauses.schedule = capture.schedule
    device = "cuda" if coreml is None and torch.cuda.is_available() else "cpu"
    net = (coreml.frontend() if coreml is not None and hasattr(coreml, "frontend")
           else load_network(state).to(device))
    decoder = coreml if coreml is not None else vocoder(device, state)
    inside = False
    previous = None
    previous_inside = False
    reset_history = {}
    quote_history = {}
    clause_history = {}
    for sentence, following in sentence_windows(
            source, tag_gaps=state.get("tag_gaps", False), paragraphs="paragraphs" in state,
            layout="layout" in state.get("paragraphs", {}),
            inverted="inverted" in state.get("relative", {}),
            peek=state.get("turns", {}).get("buffered", False)):
        # Normalize complete windows so UTF-8 reads can split a numeric suffix.
        # Alignment experiments retain the original printed word clock.
        if normalize is not None:
            sentence, following = normalize(sentence), normalize(following)
        clock = [] if wave_pauses is not None else None
        with torch.inference_mode():
            x = frame_inputs(net, sentence, lexicon, state, streaming=True, inside=inside,
                             previous=previous, previous_inside=previous_inside, reset_history=reset_history,
                             clause_history=clause_history, following=following, pause_clock=clock,
                             quote_history=quote_history)
            previous_inside = inside
            if "paragraphs" in state or "turns" in state:
                from inference.models.reading_paragraphs import previous_chunk
                previous = previous_chunk(sentence, x)
            x = x.to(device)
            gain = None
            if "relative" in state:
                from inference.models.reading_relative import envelope
                gain = envelope(sentence, x, state["relative"], inside)
            if trace is not None and wave_pauses is None:
                trace(x, gain)
            if ("turns" in state or "relative" in state or state.get("tag_gaps") or
                    "dialogue" in state.get("prominence", {})):
                from inference.models.reading_dialogue import quoted
                _, inside = quoted(sentence, inside)
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
            if coreml is not None:
                if capture is not None:
                    raise ValueError("Acoustic export needs the Torch reader")
                mel = coreml.acoustics(net, x, valid)
            else:
                prediction = net(x, valid)
                mel = prediction[0]
                if capture is not None:
                    capture.window(net, sentence, x, gain, prediction)
        from inference.models.reading_air import texture
        current = decoder
        if "excitation" in state:
            from inference.models.reading_excitation import ExcitedDecoder
            current = ExcitedDecoder(decoder, state["excitation"], sentence, mel)
        audio = pcm(mel, current, texture(net, sentence, x, mel), gain=gain)
        if wave_pauses is None:
            yield from audio
        else:
            yield from wave_pauses.play(sentence, clock, x, gain, audio)
    if wave_pauses is not None:
        yield from wave_pauses.finish()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", metavar="ENGINE",
                        help=f"Optional engine (default: {DEFAULT}). Use --list for available engines.")
    parser.add_argument("text", nargs="?", metavar="TEXT", help="English text to play as it is generated")
    parser.add_argument("--stream", action="store_true",
                        help="Read UTF-8 stdin, play on a terminal, pipe 22050 Hz mono s16le or save WAV with -o")
    parser.add_argument("--vocoder", choices=("hifi", "vocos"),
                        help="Select the waveform decoder for a neural acoustic model")
    parser.add_argument("--coreml", type=Path, metavar="PACKAGE_FOLDER",
                        help="Use exported Core ML acoustic and HiFi-GAN packages on macOS")
    parser.add_argument("--bundle", type=Path, help="Use a complete offline Cori release")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda", "coreml"), default="auto",
                        help="Select a backend for the complete release")
    parser.add_argument("--diagnostics", action="store_true", help="Report the selected backend on stderr")
    parser.add_argument("--verify-bundle", action="store_true", help="Verify every file in the release")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--models", type=Path, help="Override the local model folder")
    parser.add_argument("--dictionary", type=Path, default=WORK/"hard20/pronunciation.dict")
    parser.add_argument("-o", "--output", type=Path, help="Save WAV without starting a player")
    args = parser.parse_args(argv)
    if not args.stream and args.text is None:
        args.text, args.engine = args.engine, None
    if args.engine is None:
        use_hifi = (args.coreml or args.bundle or args.verify_bundle or args.backend != "auto"
                    or args.vocoder == "hifi" or (not args.models and not args.vocoder
                    and (ROOT/"local/coreml/bundle.json").is_file()
                    and not (WORK/"neural"/(DEFAULT+".pt")).is_file()))
        args.engine = HIFI if use_hifi else DEFAULT
    if args.engine not in CHOICES:
        parser.error(f"Unknown engine {args.engine!r}. Use --list for available engines.")
    if args.engine == VITS and (args.bundle or args.verify_bundle or args.coreml or args.vocoder
                                or args.backend not in ("auto", "cpu")):
        parser.error("vits-piper uses the local CPU ONNX reader with its own decoder")
    if not (args.list or args.verify_bundle):
        if args.stream and (args.text is not None or args.engine not in (*READERS, VITS)):
            parser.error("Use cori.py --stream with text on stdin")
        if not (args.text or args.stream):
            parser.error('Use cori.py [ENGINE] "English text" or cori.py --list')
        if args.vocoder and args.engine not in READERS:
            parser.error("--vocoder requires a neural acoustic checkpoint")
        if args.engine in (DEFAULT, DIALOGUE) and (args.coreml or args.vocoder == "hifi"):
            parser.error(f"{args.engine} uses the Vocos decoder")
        if args.engine in (HIFI, TIMING) and args.vocoder == "vocos":
            parser.error(f"{args.engine} uses the HiFi-GAN decoder")
        if args.coreml and (args.engine not in READERS or args.vocoder == "vocos"):
            parser.error("--coreml requires a neural reading checkpoint and HiFi-GAN")
    return parser, args


def write_reading(args, lexicon, state, *, coreml=None):
    from inference.playback.reading_stream import write

    source = sys.stdin.buffer if args.stream else io.BytesIO(args.text.encode())
    # Different convolution shapes can otherwise switch TF32 kernels at seams.
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        write(stream_audio(source, lexicon, state, coreml=coreml, normalize=expand_ordinals), args.output,
              playback=not args.stream)


def play_bundle(args, folder):
    from inference.backends.reading_bundle import Bundle
    from inference.backends.reading_graphs import installed

    bundle = Bundle(folder)
    if args.verify_bundle:
        bundle.verify()
        print("Cori bundle verified.")
        return
    if args.backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    kind, state, coreml = bundle.reader(args.backend)
    if args.diagnostics:
        print(f"Cori backend: {kind}", file=sys.stderr)
    dictionary = (bundle.assets/"pronunciation.dict" if args.dictionary == WORK/"hard20/pronunciation.dict"
                  else args.dictionary)
    lexicon = read_lexicon(dictionary)
    with installed(coreml, bundle.assets):
        write_reading(args, lexicon, state, coreml=coreml)
    if not args.stream and args.output is not None and args.output != Path("-"):
        print(args.output, flush=True)


def play_file(path):
    player = shutil.which("afplay") or shutil.which("paplay") or shutil.which("aplay")
    if not player or subprocess.run([player, str(path)]).returncode:
        print("Playback unavailable. The WAV is saved above.", file=sys.stderr)


def main():
    parser, args = parse_args()
    folder = args.bundle or ROOT/"local/coreml"
    bundle_present = (folder/"bundle.json").is_file()

    def checkpoint(kind):
        folder = args.models or WORK/"neural"
        return folder/(kind+".pt")
    if args.list:
        for kind in CHOICES:
            ready = checkpoint(kind).is_file() or (kind == HIFI and bundle_present)
            if kind == VITS:
                from inference.playback.vits import paths
                ready = all(path.is_file() for path in paths(args.models))
            status = "ready" if ready else "untrained"
            print(kind, status + (" (default)" if kind == args.engine else ""))
        return
    if args.engine == VITS:
        from inference.playback.vits import play
        try:
            play(args)
        except (ImportError, OSError, ValueError) as exc:
            parser.error(f"{exc}. See docs/readers.md")
        return
    use_bundle = (args.engine == HIFI and not (args.models or args.coreml) and args.vocoder != "vocos")
    if args.bundle and not use_bundle:
        parser.error(f"Use --bundle with {HIFI}")
    if args.verify_bundle or (use_bundle and (args.bundle or bundle_present)):
        os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        try:
            play_bundle(args, folder)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.backend != "auto":
        parser.error("--backend requires the complete Cori release")
    model = checkpoint(args.engine)
    if not model.exists():
        parser.error(f"No local checkpoint at {model}. See docs/control-lab.md")
    os.environ["PATH"] = str(ROOT/"local/bin")+os.pathsep+os.environ.get("PATH", "")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(model, map_location="cpu", weights_only=True)
    if args.engine in READERS and state["kind"] not in (*NEURAL, "reading"):
        parser.error("Expected a neural speech checkpoint")
    if args.engine in SELECTED:
        decoder = "hifi" if args.engine in (HIFI, TIMING) else "vocos"
        if state["kind"] != "reading" or state.get("vocoder", "hifi") != decoder:
            parser.error(f"Expected a {decoder} reader for {args.engine}")
    if args.engine in ("local", "attention") and (state["kind"] != "reading" or
            state["attention"] != (args.engine == "attention")):
        parser.error("Checkpoint and context architecture disagree")
    if args.engine not in READERS and state["kind"] != args.engine:
        parser.error("Checkpoint and engine disagree")
    if args.vocoder:
        if state["kind"] != "reading":
            parser.error("--vocoder requires a neural acoustic checkpoint")
        state["vocoder"] = args.vocoder
    try:
        coreml = None
        if args.coreml:
            from inference.backends.reading_coreml import CoreMLReader
            if state["kind"] != "reading" or state.get("vocoder", "hifi") != "hifi":
                raise ValueError("--coreml requires a neural reading checkpoint and HiFi-GAN")
            coreml = CoreMLReader(args.coreml, model, lambda: vocoder("cpu", state))
        lexicon = read_lexicon(args.dictionary)
        if args.stream or (state["kind"] == "reading" and
                           (args.engine in SELECTED or args.output in (None, Path("-")) or "waveform_turns" in state)):
            write_reading(args, lexicon, state, coreml=coreml)
            if not args.stream and args.output not in (None, Path("-")):
                print(args.output, flush=True)
            return
        controls = predict(expand_ordinals(args.text), lexicon, state, coreml=coreml)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    dest = args.output or WORK/(args.engine+".wav")
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if state["kind"] == "reading":
        from inference.models.vocoder import RATE
        write_pcm(controls[0].numpy(), dest, RATE)
    else:
        write_pcm(controls[0].numpy(), dest)
    print(dest, flush=True)
    if not args.output:
        play_file(dest)


if __name__ == "__main__":
    main()
