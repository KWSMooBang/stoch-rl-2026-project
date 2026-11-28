"""T046 validation (CPU): per-dimension init_logstd changes only actor_logstd.

Builds the actor exactly as RLinf does (rlinf.models.embodiment.mlp_policy.get_model, patched by
vla_residual.rlinf_ext) from the t022_grpo actor.model config with the same torch seed and compares state dicts:
  V1 scalar -1.5 (E2) vs list [-1.5]*7           -> every tensor bitwise identical (E2 path unchanged)
  V2 scalar -1.5 vs the chosen list               -> all tensors except actor_logstd identical; actor_logstd == list
  V3 wrong length / non-independent std           -> assertion
usage: PYTHONPATH=third_party/RLinf:. python -m vla_residual.validate_t046 --chosen=-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-3.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from vla_residual import rlinf_ext

CFG = Path(__file__).parent / "configs" / "t022_grpo.yaml"


def build(ls, seed=0):
    import rlinf.models.embodiment.mlp_policy as mp

    rlinf_ext._patch_mlp()
    mcfg = OmegaConf.load(CFG).actor.model
    mcfg = OmegaConf.merge(mcfg, OmegaConf.create({"vr_init": {"init_logstd": ls}}))
    torch.manual_seed(seed)
    return mp.get_model(mcfg, torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chosen", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    chosen = [float(x) for x in a.chosen.split(",")]
    res = {}
    for seed in (0, 1, 2):
        ref = build(-1.5, seed).state_dict()
        v1 = build([-1.5] * 7, seed).state_dict()
        v2 = build(chosen, seed).state_dict()
        assert ref.keys() == v1.keys() == v2.keys()
        r1 = all(torch.equal(ref[k], v1[k]) for k in ref)
        r2 = all(torch.equal(ref[k], v2[k]) for k in ref if k != "actor_logstd")
        r2b = torch.equal(v2["actor_logstd"].reshape(-1), torch.tensor(chosen, dtype=v2["actor_logstd"].dtype))
        res[f"seed{seed}"] = dict(V1_list15_bitwise_eq_scalar=r1, V2_others_bitwise_eq=r2, V2_logstd_eq_chosen=r2b,
                                  ref_logstd=ref["actor_logstd"].reshape(-1).tolist(),
                                  chosen_logstd=v2["actor_logstd"].reshape(-1).tolist(), n_tensors=len(ref))
    try:
        build([-2.0] * 6)
        res["V3_wrong_len_asserts"] = False
    except AssertionError as e:
        res["V3_wrong_len_asserts"] = True
        res["V3_msg"] = str(e)
    ok = all(v["V1_list15_bitwise_eq_scalar"] and v["V2_others_bitwise_eq"] and v["V2_logstd_eq_chosen"]
             for k, v in res.items() if k.startswith("seed")) and res["V3_wrong_len_asserts"]
    res["PASS"] = ok
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
