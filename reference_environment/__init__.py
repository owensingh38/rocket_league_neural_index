from __future__ import annotations

import polars as pl
from dataclasses import dataclass
from importlib import import_module
from typing import Mapping, Protocol

@dataclass(frozen=True)
class ReferenceRequest:
    frames: pl.DataFrame
    player_slots: tuple[int, ...]
    target_rows: tuple[int, ...]
    sample_rate: float
    elapsed_seconds: tuple[float, ...] = ()


class ReferencePlayer(Protocol):
    def predict_reference(self, request: ReferenceRequest) -> Mapping[int, pl.DataFrame]:
        ...


def resolve_reference_player(reference_player, **options) -> ReferencePlayer:
    if isinstance(reference_player, str):
        module, separator, attribute = reference_player.partition(':')

        if not separator or not module or not attribute:
            raise ValueError("Use 'module:attribute', a reference-player class, or an instance")

        reference_player = getattr(import_module(module), attribute)

    if isinstance(reference_player, type):
        reference_player = reference_player(**options)

    elif options:
        raise ValueError('Pass constructor options with a reference-player class or import path')

    if not callable(getattr(reference_player, 'predict_reference', None)):
        raise TypeError('A reference player must implement predict_reference(request)')

    return reference_player
