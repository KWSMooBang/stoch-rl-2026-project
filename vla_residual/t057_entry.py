"""T057: RLinf entry = train_embodied_agent.py with optional held-out evaluations of the UNTRAINED policy first.

VR_T057_PRE_EVAL=det,stoch (any subset, in order) -> before training, sync weights and run one RLinf evaluation per
item: det = the stock eval path (rollout mode "eval" = actor mean), stoch = same, but the rollout policy samples
(mode "train", via $VR_EVAL_MODE_FILE read by vla_residual.rlinf_ext). Then the normal EmbodiedRunner.run follows
(skip with VR_T057_EVAL_ONLY=1). Results -> $VR_LOG_DIR/pre_eval.json; episodes -> eval_episodes.jsonl (eval 0, 1, ..).
"""
import json
import os
import runpy
import sys
import time

from rlinf.runners.embodied_runner import EmbodiedRunner

_orig_run = EmbodiedRunner.run


def _run(self):
    d = os.environ["VR_LOG_DIR"]
    mf = os.environ.setdefault("VR_EVAL_MODE_FILE", os.path.join(d, "eval_mode.txt"))
    items = [x for x in os.environ.get("VR_T057_PRE_EVAL", "").split(",") if x]
    res = []
    if items:
        self.update_rollout_weights()
    for it in items:
        assert it in ("det", "stoch"), it
        with open(mf, "w") as f:
            f.write("train" if it == "stoch" else "eval")
        t0 = time.time()
        m = self.evaluate()
        out = {k: (float(v) if hasattr(v, "__float__") else str(v)) for k, v in m.items()}
        out.update(kind=it, wall_s=round(time.time() - t0, 1))
        print("[t057_pre_eval] " + json.dumps(out), flush=True)
        res.append(out)
        with open(os.path.join(d, "pre_eval.json"), "w") as f:
            json.dump(res, f, indent=1)
    if os.path.exists(mf):
        os.remove(mf)
    if os.environ.get("VR_T057_EVAL_ONLY", "0") == "1":
        return
    return _orig_run(self)


EmbodiedRunner.run = _run

if __name__ == "__main__":
    script = os.path.join(os.environ["EMBODIED_PATH"], "train_embodied_agent.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
