"""Re-express two local observations in a common horizontal frame without simulator access."""
import numpy as np

from .obs import POS_SCALE


def bar_frame(obs: np.ndarray) -> np.ndarray:
    """Origin at the bar center, +x toward seat 1, +z up. Keep seat order and slot masks.

    0:2 is each base heading relative to the bar. 5:8 gives base grasp minus
    bar center. 8:11 stores the shared frame's world direction including tilt,
    preserving absolute heading. Velocities and measured wrenches rotate in
    place (no change of torque reference point). Time and scales are unchanged.
    """
    out = obs.copy()
    heading = obs[:, 0] + 1j * obs[:, 1]
    axis = heading[0] * complex(obs[0, 8], obs[0, 9])
    turn = heading * (axis.conjugate() / abs(axis) if abs(axis) > 1e-7 else 1)
    out[:, 0], out[:, 1] = turn.real, turn.imag
    vectors = out[:, 2:29].reshape(2, 9, 3)
    xy = (vectors[:, :, 0] + 1j * vectors[:, :, 1]) * turn[:, None]
    vectors[:, :, 0], vectors[:, :, 1] = xy.real, xy.imag
    out[:, 8:11] = (axis.real, axis.imag, obs[0, 10])
    out[:, 5:8] *= -1
    offset = -xy[:, 1] / POS_SCALE
    goal = xy[:, 8] + offset
    out[:, 26], out[:, 27] = goal.real, goal.imag
    slots = out[:, 29:93].reshape(2, 8, 8)
    centers = (slots[:, :, 2] + 1j * slots[:, :, 3]) * turn[:, None]
    centers += slots[:, :, 0] * offset[:, None]
    angles = (slots[:, :, 6] + 1j * slots[:, :, 7]) * (turn[:, None] ** 2)
    slots[:, :, 2], slots[:, :, 3] = centers.real, centers.imag
    slots[:, :, 6], slots[:, :, 7] = angles.real, angles.imag
    return out
