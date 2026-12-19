"""Run main/eval_policies.py with ACT's n_action_steps overridden (main/ itself unchanged).

    N_ACTION_STEPS=8 TORCH_HOME=checkpoints/torch_home ~/miniconda3/envs/air-pnp-train/bin/python scripts/eval_nsteps.py \
        --policies act --modes place --episodes 60 --out outputs/eval/stage2_place/act_n8
N_ACTION_STEPS unset = the checkpoint's value. Applied at every policy reset (ACT builds its action queue there).
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "main"))
import policies  # noqa: E402

n = os.environ.get("N_ACTION_STEPS")
if n:
    _reset = policies.ACTPolicyRunner.reset

    def reset(self, ctx):
        self.policy.config.n_action_steps = int(n)
        _reset(self, ctx)

    policies.ACTPolicyRunner.reset = reset
    print(f"[eval_nsteps] ACT n_action_steps = {n}", flush=True)
sys.argv = [str(ROOT / "main" / "eval_policies.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
