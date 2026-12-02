from __future__ import annotations

import re
import numpy as np
import polars as pl
from types import SimpleNamespace

VERSION_COLUMN = '_rlni_native_contributions'


def spread_contributions(anchors: np.ndarray, contributions: np.ndarray,
                         frame_seconds: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    values = np.full(len(frame_seconds), np.nan, dtype=np.float64)

    for index in np.flatnonzero(np.isfinite(contributions)):
        if index == 0:
            raise ValueError('A first sample cannot represent a preceding scored interval')

        right = int(anchors[index])
        rows = np.arange(int(anchors[index - 1]) + 1, right + 1)
        rows = rows[eligible[rows]]

        if not len(rows):
            raise ValueError('A scored sample has no eligible native frames')

        seconds = np.asarray(frame_seconds[rows], dtype=np.float64)
        seconds = np.where(np.isfinite(seconds) & (seconds > 0), seconds, 0.0)

        if seconds.sum() <= 0:
            raise ValueError('A scored interval has no positive native frame duration')

        allocated = float(contributions[index]) * seconds / seconds.sum()
        # Preserve the original sample sum even after floating point division.
        allocated[-1] += float(contributions[index]) - allocated.sum()
        values[rows] = allocated

    return values


def restore_native_contributions(frame: pl.DataFrame, sample_rate: float = 10.0) -> tuple[pl.DataFrame, pl.DataFrame]:
    if VERSION_COLUMN in frame.columns and frame[VERSION_COLUMN].fill_null(False).all():
        raise ValueError('RLNI contributions have already been redistributed')

    from lgps.inference import _prepare_if_needed
    from calculate_rlni import _add_window_timing, _frame_intervals

    frame = frame.sort('frame_number')
    prepared = _prepare_if_needed(frame, sample_rate=sample_rate)
    # Match the scorer's exact anchored grid and continuity criteria.
    prepared = _add_window_timing(frame, prepared, SimpleNamespace(sample_rate=sample_rate))
    native = frame['frame_number'].cast(pl.Int64).to_numpy()
    sampled = prepared['frame_number'].cast(pl.Int64).to_numpy()
    anchors = np.searchsorted(native, sampled)

    if not np.array_equal(native[anchors], sampled):
        raise ValueError('Prepared samples are missing from the native frames')

    seconds = _frame_intervals(frame, frame.select('frame_number'))
    sample_seconds = _frame_intervals(frame, prepared)
    ticks = prepared['_sample_tick'].to_numpy()
    stints = prepared['stint_id'].to_numpy()
    directly_scored = (np.r_[False, (np.diff(ticks) == -1) & (stints[1:] == stints[:-1])]
                       if len(anchors) else np.zeros(0, dtype=bool))
    directly_scored &= sample_seconds > 0
    updates, expected = [], []

    for name in frame.columns:
        match = re.fullmatch(r'player_(\d+)_rocket_league_neural_index', name)

        if not match:
            continue

        prefix = f'player_{match[1]}_'
        known = frame[name].cast(pl.Float64).to_numpy()[anchors].copy()
        # Never reinterpret an interpolated native row as a direct sample.
        known[~directly_scored] = np.nan
        eligible = (frame['frame_is_active'].cast(pl.Boolean).fill_null(False).to_numpy()
                    & frame[prefix + 'on_field'].cast(pl.Boolean).fill_null(False).to_numpy()
                    & ~frame[prefix + 'demoed'].cast(pl.Boolean).fill_null(False).to_numpy())
        values = spread_contributions(anchors, known, seconds, eligible)
        updates.append(pl.Series(name, values, nan_to_null=True))
        identities = frame[prefix + 'id'].cast(pl.String).to_numpy()

        for player_id in frame[prefix + 'id'].drop_nulls().unique().to_list():
            expected.append({'player_id': str(player_id), 'replay_id': str(frame['replay_id'][0]),
                             'rocket_league_neural_index': float(np.nansum(known[identities[anchors] == str(player_id)]))})

    expected = pl.DataFrame(expected).group_by(['player_id', 'replay_id']).agg(
        pl.col('rocket_league_neural_index').sum())

    return frame.with_columns(*updates, pl.lit(True).alias(VERSION_COLUMN)), expected
