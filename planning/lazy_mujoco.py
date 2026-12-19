"""`mujoco` imported on first use, so modules that only touch it on the simulation path (planning.ik Kinematics,
planning.mv._WristFK, planning.to_bowl contact checks) import without MuJoCo installed (framework --real)."""
from __future__ import annotations


class _LazyMujoco:
    _mod = None

    def __getattr__(self, name):
        if _LazyMujoco._mod is None:
            import mujoco                      # noqa: PLC0415
            _LazyMujoco._mod = mujoco
        return getattr(_LazyMujoco._mod, name)


mujoco = _LazyMujoco()
