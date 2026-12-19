"""MuJoCo-free forward / inverse kinematics for the real robot (framework --real).

The kinematic chain (bodies from the world to the TCP site and the wrist camera, hinge joints, site / camera frames)
is exported ONCE from the MuJoCo model with MuJoCo installed:

    python -m framework.real.kinematics --export configs/omx_kinematics.json     # needs mujoco (sim env)
    python -m framework.real.kinematics --check configs/omx_kinematics.json      # FK / IK / wrist-camera vs MuJoCo

NumpyKinematics has the interface of planning.ik.Kinematics (fk, yaw, ik, lo / hi, base_pos / base_yaw) and runs the
same damped-least-squares IK (same seeds, same steps), with an analytic hinge Jacobian instead of mj_jacSite.
It also gives the wrist-camera pose for any joint vector (wrist_cam_pose), which the real env uses for the wrist
camera extrinsics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from planning.ik import DOWN, IKResult


# ---------------------------------------------------------------------- small rotation helpers (MuJoCo conventions)
def quat2mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


# ---------------------------------------------------------------------- export (MuJoCo, dev machine)
def export_chain(env) -> dict:
    """Chain of env.model (a PickPlaceEnv) needed for the TCP site and the wrist camera."""
    import mujoco
    m = env.model
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    if m.cam_mode[cam] != 0:
        raise ValueError("wrist camera must be fixed to its body (mode 'fixed')")
    need = set()
    for b in (m.site_bodyid[site], m.cam_bodyid[cam]):
        while b != 0:
            need.add(int(b))
            b = int(m.body_parentid[b])
    order = sorted(need)                       # MuJoCo body ids are topologically sorted (parent < child)
    arm = list(env.robot.arm_joints)
    bodies = []
    for b in order:
        joints = []
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or name not in arm:
                raise ValueError(f"unexpected joint {name!r} on the TCP / wrist-camera chain")
            joints.append({"name": name, "index": arm.index(name), "pos": m.jnt_pos[j].tolist(),
                           "axis": m.jnt_axis[j].tolist(), "qpos0": float(m.qpos0[m.jnt_qposadr[j]])})
        par = int(m.body_parentid[b])
        bodies.append({"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b),
                       "parent": order.index(par) if par in need else -1,
                       "pos": m.body_pos[b].tolist(), "quat": m.body_quat[b].tolist(), "joints": joints})
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm]
    return {
        "robot": env.robot.name if hasattr(env.robot, "name") else env.cfg.robot.name,
        "arm_joints": arm,
        "joint_range": m.jnt_range[jids].tolist(),
        "base_pos": env.base_pos.tolist(), "base_yaw": float(env.base_yaw),
        "approach_axis": list(env.robot.approach_axis), "closing_axis": list(env.robot.closing_axis),
        "bodies": bodies,
        "site": {"name": "tcp", "body": order.index(int(m.site_bodyid[site])), "pos": m.site_pos[site].tolist(),
                 "quat": m.site_quat[site].tolist()},
        "wrist_cam": {"body": order.index(int(m.cam_bodyid[cam])), "pos": m.cam_pos[cam].tolist(),
                      "quat": m.cam_quat[cam].tolist(), "fovy": float(m.cam_fovy[cam])},
        "note": "exported by python -m framework.real.kinematics --export from the MuJoCo model (sim/scene.py); "
                "world frame = sim world (table top z = 0, robot base at robot.base_pos). Re-export after changing "
                "the robot model, robot.base_pos / base_yaw_deg or robot.wrist_cam.",
    }


# ---------------------------------------------------------------------- runtime (numpy only)
class NumpyKinematics:
    def __init__(self, chain: dict, joint_limits=None):
        self.chain = chain
        self.arm_joints = list(chain["arm_joints"])
        self.n = len(self.arm_joints)
        self.jids = list(range(self.n))                  # planning.ik.Kinematics compat (len(self.jids))
        rng = np.asarray(chain["joint_range"], float)
        self.lo, self.hi = rng[:, 0].copy(), rng[:, 1].copy()
        if joint_limits is not None:                     # (n, 2) tighter limits (configs/real.yaml)
            jl = np.asarray(joint_limits, float)
            self.lo, self.hi = np.maximum(self.lo, jl[:, 0]), np.minimum(self.hi, jl[:, 1])
        self.base_pos = np.asarray(chain["base_pos"], float)
        self.base_yaw = float(chain["base_yaw"])
        self.a_loc = np.asarray(chain["approach_axis"], float)
        self.c_loc = np.asarray(chain["closing_axis"], float)
        self._b = [(int(b["parent"]), np.asarray(b["pos"], float), quat2mat(b["quat"]),
                    [(int(j["index"]), np.asarray(j["pos"], float), np.asarray(j["axis"], float), float(j["qpos0"]))
                     for j in b["joints"]]) for b in chain["bodies"]]
        s, c = chain["site"], chain["wrist_cam"]
        self._site = (int(s["body"]), np.asarray(s["pos"], float), quat2mat(s["quat"]))
        self._cam = (int(c["body"]), np.asarray(c["pos"], float), quat2mat(c["quat"]))
        self.cam_fovy = float(c["fovy"])

    @classmethod
    def load(cls, path, joint_limits=None) -> "NumpyKinematics":
        return cls(json.loads(Path(path).read_text()), joint_limits)

    # ------------------------------------------------------------------ FK
    def _bodies(self, q):
        """World pose of every chain body + world anchor / axis of every arm joint (MuJoCo mj_kinematics order)."""
        q = np.asarray(q, float)
        pos, mat, anchors, axes = [], [], np.zeros((self.n, 3)), np.zeros((self.n, 3))
        for parent, bp, bR, joints in self._b:
            pp, pR = (np.zeros(3), np.eye(3)) if parent < 0 else (pos[parent], mat[parent])
            xp, xR = pp + pR @ bp, pR @ bR
            for k, jp, ax, q0 in joints:
                anchor = xp + xR @ jp
                anchors[k], axes[k] = anchor, xR @ ax
                xR = xR @ axis_angle(ax, q[k] - q0)
                xp = anchor - xR @ jp
            pos.append(xp)
            mat.append(xR)
        return pos, mat, anchors, axes

    def _frame(self, q, which):
        pos, mat, anchors, axes = self._bodies(q)
        b, p, R = which
        return pos[b] + mat[b] @ p, mat[b] @ R, anchors, axes

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        p, R, _, _ = self._frame(q, self._site)
        return p, R

    def yaw(self, q) -> float:
        _, R = self.fk(q)
        c = R @ self.c_loc
        return float(np.arctan2(c[1], c[0]))

    def wrist_cam_pose(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Wrist camera position and MuJoCo camera rotation (x right, y up, -z forward) in the world."""
        p, R, _, _ = self._frame(q, self._cam)
        return p, R

    # ------------------------------------------------------------------ IK (= planning.ik.Kinematics.ik)
    def ik(self, target_pos, yaw: float | None = None, q_init=None, max_iters: int = 200,
           pos_tol: float = 1e-3, ang_tol: float = 1e-2, damping: float = 1e-3,
           restarts: int = 6, rng: np.random.Generator | None = None) -> IKResult:
        target_pos = np.asarray(target_pos, float)
        rng = rng or np.random.default_rng(0)
        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, float))
        mid = np.clip(np.zeros(self.n), self.lo, self.hi)
        rel = target_pos - self.base_pos
        mid[0] = (np.arctan2(rel[1], rel[0]) - self.base_yaw + np.pi) % (2 * np.pi) - np.pi
        seeds.append(mid)
        for _ in range(restarts):
            s = rng.uniform(np.maximum(self.lo, -1.6), np.minimum(self.hi, 1.6))
            s[0] = mid[0]
            seeds.append(s)
        best = None
        for s in seeds:
            r = self._solve(s, target_pos, yaw, max_iters, pos_tol, ang_tol, damping)
            if r.success:
                return r
            if best is None or r.pos_err + 0.05 * r.ang_err < best.pos_err + 0.05 * best.ang_err:
                best = r
        return best

    def _errors(self, p, R, target_pos, yaw):
        a = R @ self.a_loc
        e_pos = target_pos - p
        e_ang = np.cross(a, DOWN)
        if yaw is not None:
            c = R @ self.c_loc
            c_des = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            if c @ c_des < 0:
                c_des = -c_des
            e_ang = e_ang + np.cross(c, c_des)
        return e_pos, e_ang, a

    def _solve(self, q0, target_pos, yaw, max_iters, pos_tol, ang_tol, damping) -> IKResult:
        q = np.clip(q0.copy(), self.lo, self.hi)
        w_ang = 0.3
        for it in range(max_iters):
            p, R, anchors, axes = self._frame(q, self._site)
            e_pos, e_ang, a = self._errors(p, R, target_pos, yaw)
            pe, ae = np.linalg.norm(e_pos), np.linalg.norm(e_ang)
            if pe < pos_tol and ae < ang_tol:
                return IKResult(q, True, pe, ae, it)
            Jp = np.cross(axes, p - anchors).T                # (3, n) hinge Jacobian
            Jr = axes.T.copy()
            if yaw is None:
                Jr = (np.eye(3) - np.outer(a, a)) @ Jr
            J = np.vstack([Jp, w_ang * Jr])
            e = np.concatenate([e_pos, w_ang * e_ang])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            nrm = np.linalg.norm(dq)
            if nrm > 0.3:
                dq *= 0.3 / nrm
            q = np.clip(q + dq, self.lo, self.hi)
        p, R, _, _ = self._frame(q, self._site)
        e_pos, e_ang, _ = self._errors(p, R, target_pos, yaw)
        pe, ae = np.linalg.norm(e_pos), np.linalg.norm(e_ang)
        return IKResult(q, pe < pos_tol and ae < ang_tol, pe, ae, max_iters)


def cam_extrinsics(p, R_mj) -> np.ndarray:
    """4x4 world->camera (OpenCV x right, y down, z forward) from a MuJoCo camera pose (= PickPlaceEnv)."""
    R_wc = R_mj @ np.diag([1, -1, -1])
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ p
    return T


# ---------------------------------------------------------------------- CLI
def _check(path, n=300):
    """NumpyKinematics vs MuJoCo (planning.ik.Kinematics, env.camera_extrinsics) on random joint vectors."""
    import mujoco
    from sim import PickPlaceEnv
    env = PickPlaceEnv()
    nk = NumpyKinematics.load(path)
    rng = np.random.default_rng(0)
    ep, eR, ec, ik_same, ik_n = 0.0, 0.0, 0.0, 0, 0
    for i in range(n):
        q = rng.uniform(np.maximum(nk.lo, -1.6), np.minimum(nk.hi, 1.6))
        p1, R1 = env.kin.fk(q)
        p2, R2 = nk.fk(q)
        ep, eR = max(ep, np.abs(p1 - p2).max()), max(eR, np.abs(R1 - R2).max())
        env.data.qpos[env.arm_qadr] = q
        mujoco.mj_kinematics(env.model, env.data)
        mujoco.mj_camlight(env.model, env.data)
        ec = max(ec, np.abs(env.camera_extrinsics("wrist") - cam_extrinsics(*nk.wrist_cam_pose(q))).max())
        if i < 60:                                     # IK: same targets, same seeds
            tgt = np.r_[rng.uniform(0.12, 0.3), rng.uniform(-0.15, 0.15), rng.uniform(0.02, 0.12)]
            yaw = rng.uniform(-1.5, 1.5) if i % 2 else None
            r1 = env.kin.ik(tgt, yaw=yaw, q_init=env.home_q, rng=np.random.default_rng(i))
            r2 = nk.ik(tgt, yaw=yaw, q_init=env.home_q, rng=np.random.default_rng(i))
            ik_n += 1
            ik_same += int(r1.success == r2.success and np.abs(r1.q - r2.q).max() < 1e-6)
    print(f"FK max |dp| {ep:.2e} m, max |dR| {eR:.2e}; wrist extrinsics max diff {ec:.2e}; "
          f"IK identical (success + q within 1e-6) {ik_same}/{ik_n}")
    return ep < 1e-9 and eR < 1e-9 and ec < 1e-9 and ik_same == ik_n


if __name__ == "__main__":
    import argparse
    import sys
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "main")]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", help="write the chain JSON (needs mujoco)")
    ap.add_argument("--check", help="compare a chain JSON with MuJoCo (needs mujoco)")
    a = ap.parse_args()
    if a.export:
        from sim import PickPlaceEnv
        Path(a.export).write_text(json.dumps(export_chain(PickPlaceEnv()), indent=1))
        print(f"wrote {a.export}")
    if a.check:
        sys.exit(0 if _check(a.check) else 1)
