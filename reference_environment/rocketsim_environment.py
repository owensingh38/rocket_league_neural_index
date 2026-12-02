from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from lgps.dataset import PLAYER_CORE_FEATURES

SIM_TICK_RATE = 120
COLLISION_MESHES = Path(__file__).resolve().parent / 'collision_meshes'
CAR_FLAGS = ('on_field', 'on_ground', 'in_air', 'demoed', 'respawn_timer', 'supersonic',
             'is_single_jumping', 'is_double_jumping', 'is_dodging', 'has_dodge')
CAR_FEATURES = (*PLAYER_CORE_FEATURES, 'boost_raw', *CAR_FLAGS)


def _physics_state(sim, state, values):
    # Boxcars records angular velocity in hundredths of a radian per second.
    state.pos = sim.Vec(*values[:3])
    state.vel = sim.Vec(*values[3:6])
    state.ang_vel = sim.Vec(*(values[6:9] / 100.0))
    matrix = Rotation.from_quat(values[9:13]).as_matrix()
    state.rot_mat = sim.RotMat(*(sim.Vec(*axis) for axis in matrix.T))

    return state


def _car_state(sim, row, slot):
    prefix = f'player_{slot}_'
    values = np.array([row[prefix + feature] for feature in PLAYER_CORE_FEATURES], dtype=float)
    state = sim.CarState()

    if not (row[prefix + 'on_field'] and np.isfinite(values).all() and np.linalg.norm(values[9:]) > 1e-6):
        state.is_demoed = True
        timer = row[prefix + 'respawn_timer']
        state.demo_respawn_timer = float(timer) if timer is not None and timer > 0 else 3.0

        return state

    _physics_state(sim, state, values)
    state.boost = float(np.clip(row[prefix + 'boost_raw'], 0, 255) * 100.0 / 255.0)
    state.is_on_ground = bool(row[prefix + 'on_ground'])
    state.wheels_with_contact = (state.is_on_ground,) * 4
    state.is_jumping = bool(row[prefix + 'is_single_jumping'])
    state.has_double_jumped = bool(row[prefix + 'is_double_jumping'])
    state.is_flipping = bool(row[prefix + 'is_dodging'])
    state.has_flipped = not bool(row[prefix + 'has_dodge'])
    state.has_jumped = state.is_jumping or state.has_double_jumped or state.is_flipping
    state.last_controls = sim.CarControls(jump=bool(row[prefix + 'is_holding_jump']))

    return state


def _predicted_features(state):
    # RocketSim exposes rotation as forward, right, and up column vectors.
    matrix = np.column_stack([axis.as_numpy() for axis in (state.rot_mat.forward, state.rot_mat.right,
                                                          state.rot_mat.up)])

    return (
        *state.pos.as_numpy(), *state.vel.as_numpy(), *(state.ang_vel.as_numpy() * 100.0),
        *Rotation.from_matrix(matrix).as_quat(), state.boost * 255.0 / 100.0,
        float(not state.is_demoed), float(state.is_on_ground), float(not state.is_on_ground and not state.is_demoed),
        float(state.is_demoed), state.demo_respawn_timer, float(state.is_supersonic),
        float(state.is_jumping), float(state.has_double_jumped),
        float(state.is_flipping), float(not state.has_flipped),
    )
