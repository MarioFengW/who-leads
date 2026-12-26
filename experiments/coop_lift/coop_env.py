"""Cooperative two-arm carry task built on robosuite TwoArmLift.

Two Kinova3 arms face each other across the table. Each grasps one pot handle;
together they lift the pot, carry it around a red pillar (left or right), and
bring it to a goal area on the far side. Each arm is meant to be controlled by
its own policy; obs_for(i, mode) builds that arm's observation.
"""
import numpy as np
import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.two_arm_lift import TwoArmLift
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

OBST_POS = np.array([0.04, 0.0])      # pillar xy (world)
OBST_HALF = np.array([0.025, 0.025, 0.065])   # low pillar: pot must go around, arms pass over
START_X = (-0.17, -0.13)
GOAL_XY = np.array([0.20, 0.0])
GOAL_RADIUS = 0.06


class CoopCarry(TwoArmLift):
    def __init__(self, **kw):
        kw.setdefault("robots", ["Kinova3", "Kinova3"])
        kw.setdefault("env_configuration", "opposed")
        kw.setdefault("has_renderer", False)
        kw.setdefault("has_offscreen_renderer", False)
        kw.setdefault("use_camera_obs", False)
        kw.setdefault("ignore_done", True)
        kw.setdefault("horizon", 500)
        super().__init__(**kw)

    # ---------- scene ----------
    def _load_model(self):
        super()._load_model()
        self.placement_initializer = UniformRandomSampler(
            name="ObjectSampler", mujoco_objects=self.pot,
            x_range=list(START_X), y_range=[-0.02, 0.02],
            ensure_object_boundary_in_range=False, ensure_valid_placement=False,
            reference_pos=self.table_offset, rotation=(np.pi - 0.1, np.pi + 0.1),
            rng=self.rng)
        self.obstacle = BoxObject(name="obstacle", size=list(OBST_HALF),
                                  rgba=[0.85, 0.1, 0.1, 1], joints=None)
        z = self.table_offset[2] + OBST_HALF[2]
        self.obstacle.get_obj().set("pos", f"{OBST_POS[0]} {OBST_POS[1]} {z}")
        self.model = ManipulationTask(mujoco_arena=self.model.mujoco_arena,
                                      mujoco_robots=[r.robot_model for r in self.robots],
                                      mujoco_objects=[self.pot, self.obstacle])

    def _setup_references(self):
        super()._setup_references()
        self.obst_geom_ids = [self.sim.model.geom_name2id(g) for g in self.obstacle.contact_geoms]
        pot_geoms = []
        for g in self.pot.contact_geoms:
            pot_geoms.append(self.sim.model.geom_name2id(g))
        self.pot_geom_ids = set(pot_geoms)

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.forward()   # positions are stale until forward(); before Dec 13 phase 7 rest_z was 0 -> lifted() always True
        self.rest_z = float(self.sim.data.body_xpos[self.pot_body_id][2])
        self.stats = dict(obstacle_hits=0, max_tilt_deg=0.0, route=0, max_pull=0.0)

    # ---------- task quantities ----------
    def pot_pos(self):
        return np.array(self.sim.data.body_xpos[self.pot_body_id])

    def tilt_deg(self):
        mat = T.quat2mat(self._pot_quat)
        return float(np.degrees(np.arccos(np.clip(mat[2, 2], -1, 1))))

    def handle_pos(self, i):
        return np.array(self._handle0_xpos if i == 0 else self._handle1_xpos)

    def eef_pos(self, i):
        return np.array(self.sim.data.site_xpos[self.robots[i].eef_site_id["right"]])

    def eef_force(self, i):
        r = self.robots[i]
        return np.array(r.get_sensor_measurement(f"{r.gripper['right'].naming_prefix}force_ee"))

    def eef_torque(self, i):
        r = self.robots[i]
        return np.array(r.get_sensor_measurement(f"{r.gripper['right'].naming_prefix}torque_ee"))

    def grasping(self, i):
        g = self.robots[i].gripper["right"]
        geoms = self.pot.handle0_geoms if i == 0 else self.pot.handle1_geoms
        return bool(self._check_grasp(gripper=g, object_geoms=geoms))

    def touching_obstacle(self):
        for c in self.sim.data.contact[: self.sim.data.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.obst_geom_ids:
                    name = self.sim.model.geom_id2name(b) or ""
                    if "table" not in name:
                        return True
        return False

    def lifted(self):
        return self.pot_pos()[2] > self.rest_z + 0.04

    def at_goal(self):
        return np.linalg.norm(self.pot_pos()[:2] - GOAL_XY) < GOAL_RADIUS

    def task_success(self):
        return self.at_goal() and self.lifted() and self.tilt_deg() < 30 and self.grasping(0) and self.grasping(1)

    def pull_force(self):
        """How hard the arms pull the pot apart (+) or squeeze it (-), N, along the handle axis."""
        axis = self.handle_pos(1) - self.handle_pos(0)
        axis /= np.linalg.norm(axis) + 1e-9
        # force sensor reads force the gripper exerts on the world-ish; project both
        f0 = self.eef_force(0); f1 = self.eef_force(1)
        return float(0.5 * (np.dot(f1, axis) - np.dot(f0, axis)))

    def step(self, action):
        out = super().step(action)
        s = self.stats
        if self.touching_obstacle():
            s["obstacle_hits"] += 1
        if self.lifted():
            s["max_tilt_deg"] = max(s["max_tilt_deg"], self.tilt_deg())
        p = self.pot_pos()
        if s["route"] == 0 and abs(p[0] - OBST_POS[0]) < 0.02 and self.lifted():
            s["route"] = int(np.sign(p[1])) or 1
        return out

    # ---------- per-arm observations ----------
    def obs_for(self, i, mode="blind"):
        """mode: 'blind'  = own proprio + pot pose (+ goal implicitly fixed)
                 'force'  = blind + own wrist force/torque
                 'partner'= blind + partner end-effector position (MIMIC-D style)"""
        r = self.robots[i]
        pf = r.robot_model.naming_prefix
        ob = self._observables
        own = [ob[f"{pf}joint_pos_cos"].obs, ob[f"{pf}joint_pos_sin"].obs, ob[f"{pf}joint_vel"].obs,
               self.eef_pos(i), ob[f"{pf}eef_quat"].obs, ob[f"{pf}gripper_qpos"].obs]
        pot = [self.pot_pos(), np.array(self._pot_quat), self.handle_pos(i)]
        parts = own + pot
        if mode in ("force", "force+partner"):
            parts += [self.eef_force(i) / 50.0, self.eef_torque(i) / 5.0]
        if mode in ("partner", "force+partner"):
            parts += [self.eef_pos(1 - i)]
        return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])

    def base_rot(self, i):
        body = self.robots[i].robot_model.root_body
        return np.array(self.sim.data.get_body_xmat(body))
