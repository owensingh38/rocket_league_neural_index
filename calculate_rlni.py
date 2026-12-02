from __future__ import annotations

import numpy as np
import polars as pl
import RocketSim as sim
import torch
from pathlib import Path
from scipy.spatial.transform import Rotation
from lgps.dataset import SOURCE_HZ, goal_rows_and_teams, resolve_match_roster, source_player_slots
from lgps.inference import (
    MODEL_PATH as LGPS_MODEL_PATH,
    PROBABILITY_COLUMNS,
    _prepare_if_needed,
    _read_frame,
    load_native_lgps_model,
    predict_lgps_probabilities,
)
from lgps.targets import open_horizon
from shared import (
    BALL_FEATURES, CONTEXT_FEATURES, MAX_PLAYERS_PER_TEAM, PLAYER_FEATURES, PLAYER_SLOTS, BatchDevice,
)
from reference_environment import ReferenceRequest, resolve_reference_player
from reference_environment.rlni_integration import VERSION_COLUMN, spread_contributions
from reference_environment.rocketsim_environment import (
    CAR_FEATURES, COLLISION_MESHES, SIM_TICK_RATE, _car_state, _physics_state, _predicted_features,
)

CONTROL_FEATURES = ('is_holding_jump', 'is_boosting', 'handbrake', 'throttle', 'steer', 'pitch', 'yaw', 'roll')
RLNI_SUFFIX = '_rocket_league_neural_index'
ROTATION_FEATURES = tuple(f'rot_{axis}' for axis in 'xyzw')


def _replay_frames(source: str | Path | pl.DataFrame) -> pl.DataFrame:
    if isinstance(source, pl.DataFrame):
        return source

    path = Path(source).expanduser()
    if path.suffix.lower() == '.replay':
        from analyzerl_boxcars import parse_replay

        return parse_replay(path, event_tagging=True)

    if path.suffix.lower() in ('.parquet', '.csv'):
        return _read_frame(path)

    raise ValueError('Expected a .replay, .parquet, or .csv replay file')


def _goal_value(probabilities: np.ndarray) -> np.ndarray:
    blue, orange = probabilities[:, :2].astype(np.float64).T
    goal_probability = blue + orange
    # Value the next scoring team conditional on a goal occurring.
    return np.divide(blue - orange, goal_probability, out=np.full_like(blue, np.nan),
                     where=goal_probability > 0)


def _add_window_timing(frame, prepared, model_config, *, select_samples=False):
    # Recover tick indices from LGPS's anchors to detect missing ticks even
    # when the rounded native-frame spacing alternates at fractional rates.
    native_frames = frame['frame_number'].cast(pl.Int64).to_numpy()
    sampled_frames = prepared['frame_number'].cast(pl.Int64).to_numpy()
    stints = prepared['stint_id'].cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
    anchors = dict(zip(stints, sampled_frames))
    goal_rows, _ = goal_rows_and_teams(frame)
    goals = np.flatnonzero(goal_rows)
    pre_goal = goals[goals > 0][::-1] - 1
    native_stints = frame['stint_id'].cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
    anchors.update(zip(native_stints[pre_goal], native_frames[pre_goal]))
    offsets = np.fromiter((anchors[stint] for stint in stints), dtype=np.int64) - sampled_frames
    ticks = np.rint(offsets * model_config.sample_rate / SOURCE_HZ).astype(np.int64)
    stint_ids, first_rows = np.unique(native_stints, return_index=True)
    if '_stint_start_frame' not in prepared.columns:
        stint_starts = native_frames[first_rows[np.searchsorted(stint_ids, stints)]]
        prepared = prepared.with_columns(pl.Series('_stint_start_frame', stint_starts))

    prepared = prepared.with_columns(pl.Series('_sample_tick', ticks))
    if select_samples:
        on_grid = (offsets >= 0) & (offsets == np.rint(ticks * SOURCE_HZ / model_config.sample_rate))
        prepared = prepared.filter(pl.Series(on_grid))
    return prepared


def _rlni_horizon_scale(config):
    horizon = config.horizon_seconds
    if open_horizon(horizon):
        return 1.0
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError('RLNI requires a positive, finite LGPS horizon or an open horizon')
    return horizon


def _frame_intervals(source: pl.DataFrame, prepared: pl.DataFrame) -> np.ndarray:
    native = source['frame_number'].cast(pl.Int64).to_numpy()
    sampled = prepared['frame_number'].cast(pl.Int64).to_numpy()
    durations = np.diff(sampled) / SOURCE_HZ
    source_rows = np.searchsorted(native, sampled)

    # Prefer native frame deltas, including frames omitted when sampling for
    # LGPS. Use absolute timestamps or nominal native spacing as fallbacks.
    for name in ('seconds_elapsed', 'frame_seconds_elapsed', 'frame_time', '_source_time', 'frame_delta'):
        if name not in source.columns:
            continue

        values = source[name].cast(pl.Float64, strict=False).to_numpy()

        if name == 'frame_delta':
            steps = values[1:]
            invalid = ~np.isfinite(steps) | (steps < 0)
            times = np.r_[0.0, np.cumsum(np.where(invalid, 0.0, steps))]
            invalid_count = np.r_[0, np.cumsum(invalid)]
            valid = np.diff(invalid_count[source_rows]) == 0
        else:
            times = values
            valid = np.ones(durations.shape, dtype=bool)

        measured = np.diff(times[source_rows])
        np.copyto(durations, measured, where=valid & np.isfinite(measured) & (measured >= 0))

    return np.r_[0.0, durations]


def _reference_frames(prepared, reference, slot, eligible_rows):
    row_dtype = reference.schema.get('target_row')

    if row_dtype is None or not row_dtype.is_integer():
        raise ValueError(f'Reference for slot {slot} requires an integer target_row column')

    rows = reference['target_row'].to_list()

    if len(set(rows)) != len(rows) or not eligible_rows.issuperset(rows):
        raise ValueError(f'Reference for slot {slot} contains duplicate or ineligible target rows')

    prefix = f'player_{slot}_'
    recorded = prepared[rows]
    features = reference.drop('target_row')

    if not features.width or set(features.columns) - set(PLAYER_FEATURES):
        raise ValueError(f'Reference for slot {slot} must supply unprefixed player features')

    rotation_fields = set(ROTATION_FEATURES).intersection(features.columns)

    if rotation_fields:
        if len(rotation_fields) != len(ROTATION_FEATURES):
            raise ValueError(f'Reference for slot {slot} must supply all four quaternion components')

        # Keep the same quaternion hemisphere as the recorded orientation.
        actual_rotation = recorded.select(prefix + name for name in ROTATION_FEATURES).to_numpy()
        rotation = features.select(ROTATION_FEATURES).to_numpy()
        signs = np.where((rotation * actual_rotation).sum(axis=1) >= 0, 1, -1)
        features = features.with_columns(
            pl.Series(name, rotation[:, index] * signs) for index, name in enumerate(ROTATION_FEATURES)
        )

    variants = recorded.with_columns(
        series.cast(recorded.schema[prefix + series.name]).alias(prefix + series.name)
        for series in features.get_columns()
    )
    return rows, variants


def _score_replay(source, lgps, reference_player, lgps_batch_size):
    horizon_scale = _rlni_horizon_scale(lgps.config)
    raw = 'frame_is_active' in source.columns

    if raw and not source['frame_is_active'].cast(pl.Boolean, strict=False).any():
        return None

    prepared = _prepare_if_needed(source, sample_rate=lgps.config.sample_rate)

    if prepared.is_empty():
        return None

    if raw:
        roster, _ = resolve_match_roster(source)
        slot_map = {team * MAX_PLAYERS_PER_TEAM + position + 1: slot for team, slots in roster.items()
                    for position, slot in enumerate(slots)}
    else:
        slot_map = {slot: slot for slot in PLAYER_SLOTS if prepared[f'player_{slot}_team_id'].is_in([0, 1]).any()}

    prepared = _add_window_timing(source, prepared, lgps.config, select_samples=not raw)

    if prepared.is_empty():
        return None

    elapsed_seconds = _frame_intervals(source, prepared)
    target_rows = tuple(prepared.with_row_index('target_row').filter(
        (pl.col('_sample_tick').diff() == -1)
        & (pl.col('stint_id') == pl.col('stint_id').shift())
        & pl.Series(elapsed_seconds > 0)
    )['target_row'].to_list())
    request = ReferenceRequest(
        prepared, tuple(slot_map), target_rows, lgps.config.sample_rate,
        tuple(elapsed_seconds[list(target_rows)]),
    )
    scenarios = reference_player.predict_reference(request) if target_rows and slot_map else {}

    if set(scenarios) - slot_map.keys():
        raise ValueError('Reference player returned an unknown prepared player slot')

    eligible_rows = set(target_rows)
    actual = predict_lgps_probabilities(prepared, lgps, batch_size=lgps_batch_size)
    actual_value = _goal_value(actual)
    columns = [pl.Series(name, actual[:, index]) for index, name in enumerate(PROBABILITY_COLUMNS)]

    for slot, source_slot in slot_map.items():
        values = np.full(prepared.height, np.nan, dtype=np.float32)
        reference = scenarios.get(slot)

        if reference is not None and not reference.is_empty():
            rows, variants = _reference_frames(prepared, reference, slot, eligible_rows)
            prefix = f'player_{slot}_'
            predicted = predict_lgps_probabilities(variants, lgps, batch_size=lgps_batch_size)
            sign = np.where(variants[prefix + 'team_id'].to_numpy() == 0, 1, -1)
            margin_change = sign * (actual_value[rows] - _goal_value(predicted))
            values[rows] = margin_change * elapsed_seconds[rows] / horizon_scale

        columns.append(pl.Series(f'player_{source_slot}{RLNI_SUFFIX}', values, nan_to_null=True))

    return prepared.select('frame_number', '_sample_tick').with_columns(columns)


def _interpolate_probabilities(anchors, known, adjacent, height):
    values = np.full(height, np.nan, dtype=np.float32)
    values[anchors] = known
    pair = adjacent & np.isfinite(known[:-1]) & np.isfinite(known[1:])
    left, right = anchors[:-1][pair], anchors[1:][pair]
    low, high = values[left], values[right]
    spans = right - left

    for offset in range(1, spans.max(initial=0)):
        inside = spans > offset
        weight = np.divide(offset, spans[inside], dtype=np.float32)
        values[left[inside] + offset] = low[inside] + (high[inside] - low[inside]) * weight

    return values


def _interpolate_scores(source, samples):
    native = source['frame_number'].cast(pl.Int64).to_numpy()
    stints = source['stint_id'].to_numpy()
    active = (source['frame_is_active'].cast(pl.Boolean, strict=False).fill_null(False).to_numpy()
              if 'frame_is_active' in source.columns else np.ones(source.height, dtype=bool))
    breaks = (np.diff(native) != 1) | (stints[1:] != stints[:-1]) | ~active[1:] | ~active[:-1]
    segments = np.r_[0, np.cumsum(breaks)]
    sampled = (samples['frame_number'].cast(pl.Int64).to_numpy()
               if samples is not None else np.empty(0, dtype=np.int64))
    anchors = np.searchsorted(native, sampled)
    ticks = samples['_sample_tick'].to_numpy() if samples is not None else np.empty(0, dtype=np.int64)
    # Interpolate between consecutive model ticks within uninterrupted play.
    adjacent = (np.diff(ticks) == -1) & (segments[anchors[1:]] == segments[anchors[:-1]])

    player_columns = {f'player_{slot}{RLNI_SUFFIX}': f'player_{slot}_' for slot in source_player_slots(source.columns)
                      if source[f'player_{slot}_team_id'].is_in([0, 1]).any()}
    columns = []
    native_seconds = _frame_intervals(source, source.select('frame_number'))

    for name in (*PROBABILITY_COLUMNS, *player_columns):
        values = np.full(source.height, np.nan, dtype=np.float32)

        if samples is not None and name in samples.columns:
            known = samples[name].to_numpy()

            if name in player_columns:
                prefix = player_columns[name]
                eligible = (active
                            & source[prefix + 'on_field'].cast(pl.Boolean, strict=False).fill_null(False).to_numpy()
                            & ~source[prefix + 'demoed'].cast(pl.Boolean, strict=False).fill_null(False).to_numpy())
                values = spread_contributions(anchors, known, native_seconds, eligible)
            else:
                values = _interpolate_probabilities(anchors, known, adjacent, source.height)

        columns.append(pl.Series(name, values, nan_to_null=True))

    return source.select('replay_id', 'frame_number').with_columns(*columns, pl.lit(True).alias(VERSION_COLUMN))


def calculate_rlni(source: str | Path | pl.DataFrame, *, reference_player=None, reference_player_options=None,
                   lgps_model_path=LGPS_MODEL_PATH,
                   collision_meshes=COLLISION_MESHES, device='auto', lgps_batch_size=256,
                   seed=42, return_summary=False, lgps_model=None):

    frames = _replay_frames(source)

    if frames is None or frames.is_empty():
        raise ValueError('No replay frames found')

    missing = {'replay_id', 'stint_id', 'frame_number'} - set(frames.columns)

    if missing:
        raise ValueError(f'Missing replay frame columns: {sorted(missing)}')

    model_device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    # Batch runners can load the large LGPS checkpoint once and reuse the
    # model across replay files, while this function still supports direct use.
    lgps = lgps_model or load_native_lgps_model(Path(lgps_model_path).expanduser(), model_device)
    if reference_player is None:
        raise ValueError('Provide a reference-player instance, class, or "module:attribute" import path')

    reference_player = resolve_reference_player(reference_player, **(reference_player_options or {}))
    results = []
    summaries = []

    for replay in frames.partition_by('replay_id', maintain_order=True):
        replay = replay.sort(pl.col('frame_number').cast(pl.Int64))

        if replay['frame_number'].n_unique() != replay.height:
            raise ValueError('frame_number must be unique within a replay')

        samples = _score_replay(replay, lgps, reference_player, lgps_batch_size)
        # Count only directly scored frames in the player totals.
        if return_summary and samples is not None:
            anchor_scores = samples.drop('_sample_tick').cast({'frame_number': replay.schema['frame_number']})
            anchor_rows = replay.drop(*(name for name in anchor_scores.columns if name != 'frame_number'), strict=False).join(
                anchor_scores, on='frame_number', how='inner', maintain_order='left',
            )
            summaries.append(summarize_rlni(anchor_rows))

        results.append(_interpolate_scores(replay, samples))

    scores = pl.concat(results, how='diagonal_relaxed')
    keys = ('replay_id', 'frame_number')
    scored = frames.drop(*(name for name in scores.columns if name not in keys), strict=False).join(
        scores, on=keys, how='left', maintain_order='left', nulls_equal=True,
    )

    if return_summary:
        summary = pl.concat(summaries) if summaries else summarize_rlni(scored.head(0))
        return scored, summary

    return scored


def summarize_rlni(frame: pl.DataFrame) -> pl.DataFrame:
    summaries = []

    for column in frame.columns:
        if not column.endswith(RLNI_SUFFIX):
            continue

        prefix = column.removesuffix(RLNI_SUFFIX)
        name = f'{prefix}_name'
        player_id = f'{prefix}_id'
        fallback = (pl.col(player_id).cast(pl.String).replace('', None).fill_null(prefix)
                    if player_id in frame.columns else pl.lit(prefix))
        player_name = pl.coalesce(pl.col(name).replace('', None), fallback) if name in frame.columns else fallback
        summaries.append(
            frame.filter(pl.col(f'{prefix}_team_id').is_in([0, 1]))
            .group_by('replay_id', player_name.alias('player_name'), maintain_order=True)
            .agg(pl.col(column).cast(pl.Float64).sum().alias('rlni'),
                 pl.col(column).count().alias('scored_frames'))
            .with_columns(pl.lit(int(prefix.split('_')[1])).alias('player_slot'))
        )

    if summaries:
        return pl.concat(summaries).select('replay_id', 'player_slot', 'player_name', 'scored_frames', 'rlni')
    return pl.DataFrame(schema={'replay_id': frame.schema['replay_id'], 'player_slot': pl.Int32,
                                'player_name': pl.String, 'scored_frames': pl.UInt32, 'rlni': pl.Float64})


def _forecast_car_features(state, values, start_tick, pickups):
    base = dict(zip(CAR_FEATURES, _predicted_features(state), strict=True))
    inputs = dict(zip(CONTROL_FEATURES, values, strict=True)) if np.isfinite(values).all() else {}
    normal = state.world_contact_normal if state.has_world_contact else sim.Vec(0, 0, 0)
    wall = abs(normal.x) > 0.5 or abs(normal.y) > 0.5
    base.update(inputs)
    base.update(
        touching_ball=state.ball_hit_info.is_valid and state.ball_hit_info.tick_count_when_hit >= start_tick,
        on_sidewall=abs(normal.x) > 0.5,
        on_backwall=abs(normal.y) > 0.5,
        on_ceiling=normal.z < -0.5,
        on_ground=state.is_on_ground and not wall and normal.z >= -0.5,
        in_air=not (state.is_on_ground or state.has_world_contact or state.is_demoed),
        is_driving=state.is_on_ground and (abs(inputs.get('throttle', 0)) > 0.01 or inputs.get('is_boosting', 0)),
        is_powersliding=state.is_on_ground and inputs.get('handbrake', 0),
        is_throttling=abs(inputs.get('throttle', 0)) > 0.01,
        in_reverse=inputs.get('throttle', 0) < -0.01,
        is_picking_up_big_boost=pickups[0],
        is_picking_up_small_boost=pickups[1],
    )
    if state.is_flipping:
        base.update(zip((f'dodge_torque_{axis}' for axis in 'xyz'), state.flip_rel_torque.as_numpy(), strict=True))
    return [base.get(name, 0.0) for name in PLAYER_FEATURES]


def _simulate_forecasts(prepared, targets, previous, controls, arena):
    cars = [arena.add_car(sim.Team.BLUE if slot <= MAX_PLAYERS_PER_TEAM else sim.Team.ORANGE,
                          sim.CarConfig.OCTANE) for slot in PLAYER_SLOTS]
    pad_xy = np.asarray(prepared.select(
        f'boost_pad_{pad:02d}_pos_{axis}' for pad in range(34) for axis in 'xy'
    ).row(0)).reshape(-1, 2)
    pads = [(pad, int(np.argmin(np.linalg.norm(pad_xy - pad.get_pos().as_numpy()[:2], axis=1))))
            for pad in arena.get_boost_pads()]
    frames = prepared['frame_number'].cast(pl.Int64).to_numpy()
    car_columns = [f'player_{slot}_{feature}' for slot in PLAYER_SLOTS for feature in PLAYER_FEATURES]
    forecast = np.empty((len(targets), len(car_columns)), dtype=np.float32)
    ball_forecast = np.empty((len(targets), len(BALL_FEATURES)), dtype=np.float32)
    pad_forecast = np.empty((len(targets), 34, 2), dtype=np.float32)
    pad_fields = [f'boost_pad_{pad:02d}_{name}' for pad in range(34) for name in ('available', 'refill_timer')]
    physics = prepared.select(*BALL_FEATURES, *pad_fields,
                              *(f'player_{slot}_{name}' for slot in PLAYER_SLOTS
                                for name in (*CAR_FEATURES, 'is_holding_jump')))
    try:
        for index, (target, source) in enumerate(zip(targets, previous, strict=True)):
            row = physics.row(int(source), named=True)
            ball = np.array([row[name] for name in BALL_FEATURES], dtype=float)
            arena.ball.set_state(_physics_state(sim, sim.BallState(), ball))
            for pad, slot in pads:
                state = sim.BoostPadState()
                state.is_active = bool(row[f'boost_pad_{slot:02d}_available'])
                state.cooldown = float(row[f'boost_pad_{slot:02d}_refill_timer'])
                pad.set_state(state)
            for j, (slot, car) in enumerate(zip(PLAYER_SLOTS, cars, strict=True)):
                car.set_state(_car_state(sim, row, slot))
                values = controls[index, j]
                inputs = dict(zip(CONTROL_FEATURES, values, strict=True)) if np.isfinite(values).all() else {}
                car.set_controls(sim.CarControls(
                    jump=inputs.get('is_holding_jump', 0) >= 0.5, boost=inputs.get('is_boosting', 0) >= 0.5,
                    handbrake=inputs.get('handbrake', 0) >= 0.5,
                    **{axis: float(inputs.get(axis, 0)) for axis in ('throttle', 'steer', 'pitch', 'yaw', 'roll')},
                ))
            start_tick = arena.tick_count
            arena.step(round((frames[target] - frames[source]) * SIM_TICK_RATE / SOURCE_HZ))
            ball_state = arena.ball.get_state()
            matrix = np.column_stack([axis.as_numpy() for axis in
                                      (ball_state.rot_mat.forward, ball_state.rot_mat.right, ball_state.rot_mat.up)])
            ball_forecast[index] = (*ball_state.pos.as_numpy(), *ball_state.vel.as_numpy(),
                                    *(ball_state.ang_vel.as_numpy() * 100.0), *Rotation.from_matrix(matrix).as_quat())
            pickups = np.zeros((len(cars), 2), dtype=bool)
            for pad, slot in pads:
                state = pad.get_state()
                pad_forecast[index, slot] = state.is_active, state.cooldown
                if row[f'boost_pad_{slot:02d}_available'] and not state.is_active:
                    for j, car in enumerate(cars):
                        if state.prev_locked_car_id == car.id:
                            pickups[j, int(slot >= 6)] = True
            for j, car in enumerate(cars):
                start = j * len(PLAYER_FEATURES)
                forecast[index, start:start + len(PLAYER_FEATURES)] = _forecast_car_features(
                    car.get_state(), controls[index, j], start_tick, pickups[j],
                )
    finally:
        for car in cars:
            arena.remove_car(car)
    actual = prepared[targets]
    # A quaternion and its negation describe the same rotation.
    for values, columns in [(ball_forecast, BALL_FEATURES), *(
        (forecast[:, j * len(PLAYER_FEATURES):], [f'player_{slot}_{name}' for name in PLAYER_FEATURES])
        for j, slot in enumerate(PLAYER_SLOTS)
    )]:
        reference = actual.select(columns[9:13]).to_numpy()
        values[(values[:, 9:13] * reference).sum(axis=1) < 0, 9:13] *= -1
    return pl.DataFrame(np.column_stack((ball_forecast, forecast, pad_forecast.reshape(len(targets), -1))),
                        schema=[*BALL_FEATURES, *car_columns, *pad_fields], orient='row')


def _interpolate_forecast_scores(prepared, scores):
    frames = prepared['frame_number'].cast(pl.Int64).to_numpy()
    anchors = scores['frame_number'].cast(pl.Int64).to_numpy()
    stints = prepared['stint_id'].to_numpy()
    fields = [name for name in scores.columns if name not in ('frame_number', 'rltm_history_frames')]
    scores_array = scores.select(fields).to_numpy()
    result = np.full((prepared.height, len(fields)), np.nan, dtype=np.float32)
    breaks = np.r_[0, np.flatnonzero((stints[1:] != stints[:-1]) | (np.diff(frames) != 1)) + 1, len(frames)]
    for left, right in zip(breaks[:-1], breaks[1:], strict=True):
        start, stop = np.searchsorted(anchors, (frames[left], frames[right - 1] + 1))
        if start == stop:
            continue
        for j, name in enumerate(fields):
            valid = np.isfinite(scores_array[start:stop, j])
            if valid.any():
                first = left if name in (*PROBABILITY_COLUMNS, 'actual_lgps_blue_minus_orange') else left + 1
                result[first:right, j] = np.interp(frames[first:right], anchors[start:stop][valid],
                                                  scores_array[start:stop, j][valid])
    return prepared.select('frame_number').with_columns(
        *(pl.Series(name, result[:, j], nan_to_null=True) for j, name in enumerate(fields)),
    ).join(scores.select('frame_number', 'rltm_history_frames'), on='frame_number',
           how='left', maintain_order='left')


class _RolloutArena:
    def __init__(self, row):
        self.arena = sim.Arena(sim.GameMode.SOCCAR, tick_rate=SIM_TICK_RATE,
                               config=sim.ArenaConfig(no_ball_rot=False))
        self.cars = [
            self.arena.add_car(sim.Team.BLUE if slot <= MAX_PLAYERS_PER_TEAM else sim.Team.ORANGE,
                               sim.CarConfig.OCTANE) for slot in PLAYER_SLOTS
        ]
        positions = np.asarray([(row[f'boost_pad_{pad:02d}_pos_x'], row[f'boost_pad_{pad:02d}_pos_y'])
                                for pad in range(34)])
        self.pads = [None] * len(positions)
        for pad in self.arena.get_boost_pads():
            slot = int(np.argmin(np.linalg.norm(positions - pad.get_pos().as_numpy()[:2], axis=1)))
            self.pads[slot] = pad
        if any(pad is None for pad in self.pads):
            raise ValueError('RocketSim boost pads do not match the replay')
        self.reset(row)

    def reset(self, row):
        self.last_quaternions = [np.array([row[f'{prefix}rot_{axis}'] for axis in 'xyzw'], dtype=float)
                                 for prefix in ('ball_', *(f'player_{slot}_' for slot in PLAYER_SLOTS))]
        ball = np.array([row[name] for name in BALL_FEATURES], dtype=float)
        self.arena.ball.set_state(_physics_state(sim, sim.BallState(), ball))
        for slot, car in zip(PLAYER_SLOTS, self.cars, strict=True):
            car.set_state(_car_state(sim, row, slot))
        for slot, pad in enumerate(self.pads):
            state = sim.BoostPadState()
            state.is_active = bool(row[f'boost_pad_{slot:02d}_available'])
            state.cooldown = float(row[f'boost_pad_{slot:02d}_refill_timer'])
            pad.set_state(state)
        self.context = {name: float(row[name]) for name in CONTEXT_FEATURES}

    def _align_quaternion(self, values, index):
        rotation = np.asarray(values[9:13])
        if float(rotation @ self.last_quaternions[index]) < 0:
            rotation = -rotation
        values[9:13] = rotation
        self.last_quaternions[index] = rotation

    def step(self, controls, ticks):
        for car, values in zip(self.cars, controls, strict=True):
            inputs = dict(zip(CONTROL_FEATURES, values, strict=True)) if np.isfinite(values).all() else {}
            car.set_controls(sim.CarControls(
                jump=inputs.get('is_holding_jump', 0) >= 0.5,
                boost=inputs.get('is_boosting', 0) >= 0.5,
                handbrake=inputs.get('handbrake', 0) >= 0.5,
                **{axis: float(inputs.get(axis, 0)) for axis in ('throttle', 'steer', 'pitch', 'yaw', 'roll')},
            ))
        pad_initial = [pad.get_state().is_active for pad in self.pads]
        first_tick = self.arena.tick_count
        before = self.arena.blue_score, self.arena.orange_score
        self.arena.step(ticks)
        ball = self.arena.ball.get_state()
        matrix = np.column_stack([axis.as_numpy() for axis in (ball.rot_mat.forward, ball.rot_mat.right, ball.rot_mat.up)])
        ball_features = [*ball.pos.as_numpy(), *ball.vel.as_numpy(), *(ball.ang_vel.as_numpy() * 100),
                         *Rotation.from_matrix(matrix).as_quat()]
        self._align_quaternion(ball_features, 0)
        pickups = np.zeros((len(self.cars), 2), dtype=bool)
        pad_features = []
        for i, (pad, available) in enumerate(zip(self.pads, pad_initial, strict=True)):
            state = pad.get_state()
            pad_features.extend((state.is_active, state.cooldown))
            if available and not state.is_active:
                for j, car in enumerate(self.cars):
                    if state.prev_locked_car_id == car.id:
                        pickups[j, int(i >= 6)] = True
        car_features = []
        for j, (car, values) in enumerate(zip(self.cars, controls, strict=True)):
            features = _forecast_car_features(car.get_state(), values, first_tick, pickups[j])
            self._align_quaternion(features, j + 1)
            car_features.extend(features)
        if np.linalg.norm(ball.vel.as_numpy()) > 1.0:
            self.context['kickoff_in_progress'] = 0.0
        if not self.context['kickoff_in_progress']:
            self.context['game_seconds_remaining'] = max(
                0.0, self.context['game_seconds_remaining'] - ticks / SIM_TICK_RATE,
            )
        after = self.arena.blue_score, self.arena.orange_score
        self.context['blue_score'] += after[0] - before[0]
        self.context['orange_score'] += after[1] - before[1]
        return [*ball_features, *car_features, *pad_features, *(self.context[name] for name in CONTEXT_FEATURES)]


@torch.inference_mode()
def generate_rlcs_rollouts(prepared, model, *, window_seconds=1.0, batch_size=32, seed=42, progress=None):
    from rltm.dataset import RLTMSequenceBuilder
    from rltm.inference import replay_forecast_windows

    targets, histories, valid = replay_forecast_windows(prepared, model.config)
    steps = round(window_seconds * model.config.sample_rate)
    if not len(targets) or steps < 1 or batch_size < 1:
        raise ValueError('Rollouts require a replay with eligible frames and positive window and batch sizes')
    numbers = prepared['frame_number'].cast(pl.Int64).to_numpy()
    stints = prepared['stint_id'].to_numpy()
    boundaries = np.flatnonzero((stints[targets[1:]] != stints[targets[:-1]]) |
                                (histories[1:, -1] != targets[:-1])) + 1
    windows_by_length = {}
    for segment in np.split(np.arange(len(targets)), boundaries):
        for offset in range(0, len(segment), steps):
            indices = segment[offset:offset + steps]
            windows_by_length.setdefault(len(indices), []).append(indices)

    fields = [*BALL_FEATURES,
              *(f'player_{slot}_{feature}' for slot in PLAYER_SLOTS for feature in PLAYER_FEATURES),
              *(f'boost_pad_{pad:02d}_{name}' for pad in range(34) for name in ('available', 'refill_timer')),
              *CONTEXT_FEATURES]
    state = np.empty((len(targets), len(fields)), dtype=np.float32)
    ahead = np.empty(len(targets), dtype=np.int32)
    start_frames = np.empty(len(targets), dtype=np.int64)
    sim.init(str(COLLISION_MESHES.resolve()))
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    builder = RLTMSequenceBuilder(model.config)
    complete = 0
    for length, windows in sorted(windows_by_length.items(), reverse=True):
        for start in range(0, len(windows), batch_size):
            grid = np.stack(windows[start:start + batch_size])
            seeds = histories[grid[:, 0]]
            mask = valid[grid[:, 0]].copy()
            history = prepared[seeds.flatten()]
            arenas = [_RolloutArena(prepared.row(int(index), named=True)) for index in seeds[:, -1]]
            rows = np.arange(seeds.size).reshape(seeds.shape)
            latest = rows[:, -1]
            shifted = np.column_stack((rows[:, 1:], seeds.size + np.arange(len(seeds)))).flatten()
            previous = numbers[seeds[:, -1]]
            start_frames[grid] = previous[:, None]
            for step, current in enumerate(grid.T):
                tokens = builder.tokenize_histories(history)
                tokens['history_valid'] = torch.from_numpy(mask)
                controls = model.sample(BatchDevice.move(tokens, device), generator=generator)['controls'][:, 0]
                target_frames = numbers[targets[current]]
                ticks = np.rint((target_frames - previous) * SIM_TICK_RATE / SOURCE_HZ).astype(int)
                state[current] = [arena.step(values, int(delta)) for arena, values, delta in
                                  zip(arenas, controls.cpu().numpy(), ticks, strict=True)]
                ahead[current] = step + 1
                previous = target_frames
                if step + 1 < length:
                    projected = pl.DataFrame(state[current], schema=fields, orient='row')
                    new_rows = history[latest].with_columns(projected.cast(
                        {field: history.schema[field] for field in fields},
                    ).get_columns())
                    history = pl.concat((history, new_rows))[shifted]
                    mask = np.column_stack((mask[:, 1:], np.ones(len(seeds), dtype=bool)))
            complete += grid.size
            if progress:
                progress(f'Generated {complete}/{len(targets)} frames')
    return prepared[targets].select('replay_id', 'frame_number', 'stint_id').with_columns(
        pl.Series('rollout_start_frame', start_frames),
        pl.Series('rollout_step', ahead),
        pl.Series('rltm_history_frames', valid.sum(axis=1)),
    ).hstack(pl.DataFrame(state, schema=fields, orient='row'))


def _conditional_team_probabilities(probabilities):
    values = probabilities.astype(np.float64, copy=False)
    goal = 1.0 - values[:, 2:3]
    return np.divide(values[:, :2], goal, out=np.full_like(values[:, :2], np.nan), where=goal > 0)


def _score_player_substitutions(recorded, forecast, actual, slot_map, lgps, batch_size, progress=None):
    actual_teams = _conditional_team_probabilities(actual)
    scores = []
    for slot, source_slot in slot_map.items():
        if progress:
            progress(f'LGPS single-player substitution {slot}/{len(slot_map)}')
        variants = recorded.with_columns(*(forecast[f'player_{slot}_{feature}'] for feature in PLAYER_FEATURES))
        predicted = _conditional_team_probabilities(
            predict_lgps_probabilities(variants, lgps, batch_size=batch_size)
        )
        team = int(slot > MAX_PLAYERS_PER_TEAM)
        margin = predicted[:, team] - predicted[:, 1 - team]
        actual_margin = actual_teams[:, team] - actual_teams[:, 1 - team]
        prefix = f'player_{source_slot}'
        scores.extend((
            pl.Series(prefix + RLNI_SUFFIX, (margin / 10.0).astype(np.float32), nan_to_null=True),
            pl.Series(prefix + '_lgps_margin_change', (margin - actual_margin).astype(np.float32), nan_to_null=True),
        ))
    return recorded.select('frame_number').with_columns(scores)


@torch.inference_mode()
def score_rlcs_replay(source, *, lgps_model_path, rltm_model_path, device='auto',
                      lgps_batch_size=256, rltm_batch_size=32, seed=42, progress=None,
                      sampled_controls_path=None):
    from rltm.inference import replay_forecast_windows, sample_replay_forecasts
    from rltm.model import load_rltm_checkpoint, resolve_rltm_device

    source = _replay_frames(source).sort('frame_number')
    roster, _ = resolve_match_roster(source)
    if source['replay_id'].n_unique() != 1 or any(len(players) != 3 for players in roster.values()):
        raise ValueError('Expected one parsed 3v3 replay')
    device = resolve_rltm_device(device)
    lgps = load_native_lgps_model(Path(lgps_model_path), device)
    rltm = load_rltm_checkpoint(Path(rltm_model_path), device)
    if lgps.config.sample_rate != rltm.config.sample_rate:
        raise ValueError('LGPS and RLTM sample rates differ')
    prepared = _prepare_if_needed(source, sample_rate=rltm.config.sample_rate, keep_all_active=True)
    targets, histories, valid = replay_forecast_windows(prepared, rltm.config)
    if not len(targets):
        raise ValueError('No eligible forecast frames')

    previous = histories[:, -1]
    if sampled_controls_path is None:
        controls = sample_replay_forecasts(prepared, rltm, histories, valid, batch_size=rltm_batch_size,
                                           seed=seed, progress=progress)
    else:
        with np.load(sampled_controls_path) as sampled:
            if not np.array_equal(sampled['frames'], prepared['frame_number'].to_numpy()[targets]):
                raise ValueError('Saved controls do not match the target frame grid')
            if not np.array_equal(sampled['history_frames'], valid.sum(axis=1)):
                raise ValueError('Saved controls do not match the history windows')
            controls = sampled['controls']
        if controls.shape != (len(targets), len(PLAYER_SLOTS), len(CONTROL_FEATURES)):
            raise ValueError('Saved controls do not match the replay roster')

    if progress:
        progress(f'RocketSim forecast for {len(targets)} frames')
    sim.init(str(COLLISION_MESHES.resolve()))
    arena = sim.Arena(sim.GameMode.SOCCAR, tick_rate=SIM_TICK_RATE, config=sim.ArenaConfig(no_ball_rot=False))
    forecast = _simulate_forecasts(prepared, targets, previous, controls, arena)
    recorded = prepared[targets]
    actual_rows = np.union1d(previous, targets)
    actual = predict_lgps_probabilities(prepared[actual_rows], lgps, batch_size=lgps_batch_size)
    actual_at_targets = actual[np.searchsorted(actual_rows, targets)]
    forecast_goals = predict_lgps_probabilities(recorded.with_columns(forecast.get_columns()), lgps,
                                                batch_size=lgps_batch_size)
    forecast = forecast.hstack(recorded.select('replay_id', 'frame_number', 'stint_id')).with_columns(
        pl.Series('rltm_history_frames', valid.sum(axis=1)),
        *(pl.Series(f'predicted_{name}', forecast_goals[:, j]) for j, name in enumerate(PROBABILITY_COLUMNS)),
    )
    scores = prepared[actual_rows].select('frame_number').with_columns(
        *(pl.Series(name, actual[:, j]) for j, name in enumerate(PROBABILITY_COLUMNS)),
        pl.Series('actual_lgps_blue_minus_orange', actual[:, 0] - actual[:, 1]),
    ).join(forecast.select('frame_number', 'rltm_history_frames',
                           *(f'predicted_{name}' for name in PROBABILITY_COLUMNS)),
           on='frame_number', how='left', maintain_order='left')
    slot_map = dict(zip(PLAYER_SLOTS, (*roster[0], *roster[1]), strict=True))
    substitutions = _score_player_substitutions(
        recorded, forecast, actual_at_targets, slot_map, lgps, lgps_batch_size, progress,
    )
    scores = scores.join(substitutions, on='frame_number', how='left', maintain_order='left')
    summary_rows = source.join(scores.filter(pl.col('rltm_history_frames').is_not_null()).cast(
        {'frame_number': source.schema['frame_number']}), on='frame_number', how='inner')
    interpolated = _interpolate_forecast_scores(prepared, scores)
    scored = source.join(interpolated.cast({'frame_number': source.schema['frame_number']}),
                         on='frame_number', how='left', maintain_order='left')
    forecast = forecast.rename({
        f'player_{slot}_{feature}': f'player_{source_slot}_{feature}'
        for slot, source_slot in slot_map.items()
        for feature in PLAYER_FEATURES
    })
    return scored, forecast, summarize_rlni(summary_rows).sort('rlni', descending=True)
