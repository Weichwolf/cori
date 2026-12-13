# SPDX-License-Identifier: GPL-3.0-only
"""Dispatch named speech graphs while keeping text and timing logic in Python."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

_backend = ContextVar("cori_graph_backend", default=None)
_assets = ContextVar("cori_bundle_assets", default=None)


@contextmanager
def installed(backend, assets=None):
    backend_token = _backend.set(backend)
    asset_token = _assets.set(assets)
    try:
        yield
    finally:
        _assets.reset(asset_token)
        _backend.reset(backend_token)


def asset(name, default):
    assets = _assets.get()
    return assets/name if assets is not None else default


def exported():
    backend = _backend.get()
    return backend is not None and backend.exported


def run(name, build, *inputs):
    backend = _backend.get()
    if backend is not None:
        return backend.evaluate(name, build, inputs)
    return build()(*inputs)


class Ensemble(nn.Module):
    def __init__(self, models, activation=None):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.activation = activation

    def forward(self, *inputs):
        results = [model(*inputs) for model in self.models]
        if self.activation == "softmax":
            results = [value.softmax(-1) for value in results]
        return torch.stack(results).mean(0)


def ensemble(name, factory, states, *inputs, activation=None):
    def build():
        models = []
        for weights in states:
            model = factory()
            model.load_state_dict(weights)
            models.append(model.eval())
        return Ensemble(models, activation)

    return run(name, build, *inputs)
