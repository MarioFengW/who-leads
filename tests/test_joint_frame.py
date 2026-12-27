import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.joint_frame import bar_frame
from who_leads.envs.tidycarry.obs import POS_SCALE


@pytest.mark.parametrize("task", ["T1", "T4", "T8"])
def test_frame(task):
    env = TidyCarryEnv(task, record=False)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        for step in range(9):
            raw = env.raw_state()
            x, y = raw["bar_mat"][:2, 0]
            rot = np.array([[x, -y], [y, x]]) / np.hypot(x, y)
            center = raw["bar_pos"][:2]
            views = np.column_stack((obs, np.ones(2, dtype=np.float32)))
            old = views.copy()
            z = bar_frame(views)
            np.testing.assert_array_equal(views, old)
            np.testing.assert_array_equal(z[:, -1], 1)
            np.testing.assert_allclose(z[:, 5:7], (raw["robot_pose"][:, :2]-center)@rot, atol=1e-6)
            np.testing.assert_allclose(z[:, 2:4], raw["robot_vel"][:, :2]@rot/env.params.max_speed, atol=1e-6)
            force = raw["wrench_sensed"][:, :2]@rot/env.params.detach_force
            np.testing.assert_allclose(z[:, 20:22], force, atol=1e-6)
            for i in range(2):
                np.testing.assert_allclose(z[i, 26:28], (raw["goal"]-center)@rot/POS_SCALE, atol=1e-6)
                space = env.obs_space
                dist = space.distances(np.array([complex(*raw["robot_pose"][i,:2])]))[0]
                slots = z[i,29:93].reshape(8,8)
                near = np.argsort(dist, kind="stable")[:8]
                near = near[dist[near] <= env.params.obstacle_range]
                assert np.count_nonzero(slots[len(near):]) == 0
                shapes = env.scene.all_walls() + env.scene.obstacles
                for j, k in enumerate(near):
                    shape = shapes[k]
                    np.testing.assert_allclose(slots[j,2:4], (shape.center-center)@rot/POS_SCALE, atol=1e-6)
                    angle = 2*(shape.yaw - np.arctan2(y, x))
                    trig = [np.cos(angle), np.sin(angle)] if shape.type == "box" else [0, 0]
                    np.testing.assert_allclose(slots[j,6:], trig, atol=1e-6)
            obs, _, done, trunc, _ = env.step(np.array([[.2,.1,.3],[-.2,-.1,.25]]))
            if done or trunc:
                break
