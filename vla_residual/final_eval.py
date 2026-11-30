"""T050: evaluation-only entry for RLinf (same code path as the in-training held-out evaluation).

Runs examples/embodiment/train_embodied_agent.py unchanged, except that EmbodiedRunner.run is replaced by
"sync actor -> rollout weights, run ONE RLinf evaluation, exit". The actor is loaded from runner.resume_dir
(a .../checkpoints/global_step_N directory, RLinf's own resume path); without resume_dir the actor keeps its
zero-initialised last layer -> residual mean 0 -> B0 (deterministic eval of the untrained policy == frozen pi0.5).

Episodes are written by the env (vla_residual.core) to $VR_LOG_DIR/eval_episodes.jsonl (eval index 0).
pi0.5 noise rep is chosen with env.eval.vla_residual.eval_noise_rep=<r> (r=0 == in-training eval noise).
usage (via run.sh): VR_ENTRY=vla_residual/final_eval.py run.sh <algo> <seed> [runner.resume_dir=...] env.eval.vla_residual.eval_noise_rep=r
"""
import json
import os
import runpy
import sys
import time

from rlinf.runners.embodied_runner import EmbodiedRunner


def _eval_only(self):
    t0 = time.time()
    self.update_rollout_weights()
    m = self.evaluate()
    out = {k: (float(v) if hasattr(v, "__float__") else str(v)) for k, v in m.items()}
    out.update(global_step=int(self.global_step), wall_s=round(time.time() - t0, 1),
               resume_dir=self.cfg.runner.get("resume_dir", None),
               eval_noise_rep=int(self.cfg.env.eval.vla_residual.get("eval_noise_rep", 0)))
    print("[final_eval] " + json.dumps(out), flush=True)
    d = os.environ.get("VR_LOG_DIR")
    if d:
        with open(os.path.join(d, "final_eval_rlinf.json"), "w") as f:
            json.dump(out, f, indent=1)


EmbodiedRunner.run = _eval_only

if __name__ == "__main__":
    script = os.path.join(os.environ["EMBODIED_PATH"], "train_embodied_agent.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
