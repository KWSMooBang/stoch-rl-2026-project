"""T066: GRPO vs PPO from finished-run logs only (CPU, no GPU, read-only on run dirs).

  CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I vla_residual/t066_analysis.py --out /outputs/StochRL/t066

Inputs (read only)
- RoboTwin adjust_bottle pi0.5 runs: $RUNS/<run>/{eval,train}_episodes.jsonl, segments.txt, stdout.log, vram_trace.txt,
  mem.jsonl. eval file: one 128-episode held-out eval per process segment; resume_step r -> eval at update r+9.
  train file: 64 episodes per update in update order (576 = 9 updates per segment).
- RoboTwin bases: /outputs/StochRL/t059/base (pi0.5), /outputs/StochRL/t063/base_rlinf (pi0).
- ManiSkill PutOnPlate pi0.5: T022/T030 metrics.json final_eval_episodes (128 eids, noise rep 0; ~0.12M env steps,
  27 updates), T050/T051 metrics.json final_256.episodes (128 eids x noise rep 0/1; ~0.29M, 66 updates).
  B0: /outputs/StochRL/t022/val/b0.json (old), /outputs/StochRL/t050/b0/rep{0,1} (new).
- GPU-h: /outputs/StochRL/results.tsv. Parameter counts: step-N full_weights.pt in /workspace/data0/t0xx/ckpt.

Statistics
- Seed value = mean over its held-out episodes; condition = mean over 3 seeds.
- 95 % CI: two-stage bootstrap (as T051): each replicate resamples the 3 seeds with replacement inside each algorithm and
  resamples held-out episodes (eid / RoboTwin seed; both noise reps of an eid together) once, shared by all runs and
  the base, so pairing by episode is kept. 10000 replicates, percentile.
- drop_cond = P(not success_at_end | success_once), per seed then averaged (nanmean inside bootstrap).
- Informative group (GRPO signal): within one update, the 8 episodes that share an initial-state seed (RoboTwin `seed`,
  ManiSkill `eid`); informative if success_once is not identical across the 8 (=> nonzero group-normalised advantage
  for the binary success reward). Update index = line // 64 inside each segment. RoboTwin group = 8 consecutive lines
  (checked: each block has one seed; 13 updates contain two groups that drew the same seed value, kept separate).
  ManiSkill group = same eid inside the update (checked: 8 groups x 8 every update).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

RUNS = "/outputs/StochRL/runs"
RESULTS = "/outputs/StochRL/results.tsv"
RT_BASE = "/outputs/StochRL/t059/base/eval_episodes.jsonl"
RT_BASE_PI0 = "/outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl"
MS_OLD_B0 = "/outputs/StochRL/t022/val/b0.json"
MS_NEW_B0 = "/outputs/StochRL/t050/b0"
ALGOS = ["GRPO", "PPO"]
KEYS = {"once": "success_once", "end": "success_at_end"}

RT27 = {"GRPO": ["t059-adjust_bottle-grpo-s0", "t060-grpo-s1", "t060-grpo-s2"],
        "PPO": ["t059-adjust_bottle-ppo-s0", "t062-ppo-s1", "t062-ppo-s2"]}
RT54 = {c: [f"t065-{c.lower()}-s{s}-u54" for s in range(3)] for c in ALGOS}
MS12 = {"GRPO": ["t022-grpo-s0", "t030-grpo-s1", "t030-grpo-s2"],
        "PPO": ["t022-ppo-s0", "t022-ppo-s1", "t030-ppo-s2"]}
MS29 = {"GRPO": ["t050-grpo-s0", "t050-grpo-s1-r1", "t050-grpo-s2-r1"],
        "PPO": ["t050-ppo-s0-r2", "t050-ppo-s1-r1", "t050-ppo-s2"]}
MS29_EXTRA_GPUH = {"t050-ppo-s2": ["t050-ppo-s2-fe1"]}
# earlier attempt of the same run (first segment of α×2 lives in the failed s0 run; sig05-s1 first try failed)
ABL_EXTRA = {"t062-grpo-alpha2-s0-r1": ["t062-grpo-alpha2-s0"], "t062-grpo-sig05-s1-r1": ["t062-grpo-sig05-s1"]}

# GRPO informative-group conditions (RoboTwin). Each run = list of pieces (failed segment + resumed run).
RT_GRPO_COND = {
    "logσ −2.5": [["t060-grpo-sig25-s0"], ["t062-grpo-sig25-s1"]],
    "logσ −1.5": [[r] for r in RT27["GRPO"]],
    "logσ −0.5": [["t060-grpo-sig05-s0"], ["t062-grpo-sig05-s1-r1"]],
    "α×0.5": [["t062-grpo-alpha05-s0"]],
    "α×2": [["t062-grpo-alpha2-s0", "t062-grpo-alpha2-s0-r1"]],
    "π0 base": [["t063-pi0-grpo-s0"]],
    "logσ −1.5, upd 28–54": [[r] for r in RT54["GRPO"]],
}
MS_GRPO_COND = {"ManiSkill 0.12M": [[r] for r in MS12["GRPO"]], "ManiSkill 0.29M": [[r] for r in MS29["GRPO"]]}


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def pct(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def gpu_h_table():
    out = {}
    with open(RESULTS) as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) > 4 and row[0] != "run_id":
                try:
                    out[row[0]] = float(row[4])
                except ValueError:
                    pass
    return out


# ------------------------------------------------------------------ held-out episodes
def rt_eval(run, at_update):
    """RoboTwin held-out eval at `at_update` (segment resume_step = at_update - 9) -> {seed: (once, end)}."""
    rs = at_update - 9
    out = {}
    for x in jl(os.path.join(RUNS, run, "eval_episodes.jsonl")):
        if x["resume_step"] == rs:
            out[(x["seed"], 0)] = (bool(x["success_once"]), bool(x["success_at_end"]))
    assert len(out) == 128, (run, at_update, len(out))
    return out


def rt_base(path=RT_BASE):
    out = {(x["seed"], 0): (bool(x["success_once"]), bool(x["success_at_end"])) for x in jl(path)}
    assert len(out) == 128
    return out


def ms_old(run):
    m = json.load(open(os.path.join(RUNS, run, "metrics.json")))
    return {(e["eid"], 0): (bool(e["success_once"]), bool(e["success_at_end"])) for e in m["final_eval_episodes"]}


def ms_new(run):
    m = json.load(open(os.path.join(RUNS, run, "metrics.json")))
    out = {(e["eid"], e["rep"]): (bool(e["success_once"]), bool(e["success_at_end"])) for e in m["final_256"]["episodes"]}
    assert len(out) == 256, run
    return out


def ms_old_b0():
    return {(e["eid"], 0): (bool(e["success_once"]), bool(e["success_at_end"])) for e in json.load(open(MS_OLD_B0))["episodes"]}


def ms_new_b0():
    out = {}
    for r in (0, 1):
        for x in jl(os.path.join(MS_NEW_B0, f"rep{r}", "eval_episodes.jsonl")):
            out[(x["eid"], r)] = (bool(x["success_once"]), bool(x["success_at_end"]))
    return out


def cube(dicts, units, reps):
    """-> once, end arrays [n_run, n_unit, n_rep] bool."""
    o = np.array([[[d[(u, k)][0] for k in reps] for u in units] for d in dicts], bool)
    e = np.array([[[d[(u, k)][1] for k in reps] for u in units] for d in dicts], bool)
    return o, e


def drop_cond(o, e):  # o, e [..., n_ep]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (o & ~e).sum(-1) / o.sum(-1)


def paired_compare(name, runs, load, base, rng, n_boot):
    """runs: {algo: [run ids]}; load(run) -> episode dict; base: episode dict."""
    data = {c: [load(r) for r in ids] for c, ids in runs.items()}
    keys = sorted(base)
    for c in ALGOS:
        for d in data[c]:
            assert set(d) == set(base), (name, c)
    units = sorted({k[0] for k in keys})
    reps = sorted({k[1] for k in keys})
    n = len(units)
    C = {c: cube(data[c], units, reps) for c in ALGOS}
    Bo, Be = cube([base], units, reps)
    EI = rng.integers(0, n, (n_boot, n))
    SI = {c: rng.integers(0, 3, (n_boot, 3)) for c in ALGOS}

    def metrics(o, e):  # o,e [n_run, n_unit, n_rep] -> per-run values
        o2, e2 = o.reshape(len(o), -1), e.reshape(len(e), -1)
        return dict(once=o2.mean(1), end=e2.mean(1), drop_cond=drop_cond(o2, e2))

    out = dict(name=name, runs=runs, n_units=n, reps=reps, n_episodes_per_run=n * len(reps), n_boot=n_boot)
    point = {c: metrics(*C[c]) for c in ALGOS}
    point["base"] = metrics(Bo, Be)
    boot = {c: {k: np.empty(n_boot) for k in point[c]} for c in ALGOS + ["base"]}
    for b in range(n_boot):
        ei = EI[b]
        mb = metrics(Bo[:, ei], Be[:, ei])
        for k, v in mb.items():
            boot["base"][k][b] = np.nanmean(v)
        for c in ALGOS:
            si = SI[c][b]
            mc = metrics(C[c][0][si][:, ei], C[c][1][si][:, ei])
            for k, v in mc.items():
                boot[c][k][b] = np.nanmean(v)
    for c in ALGOS + ["base"]:
        out[c] = {}
        for k, v in point[c].items():
            row = dict(mean=float(np.nanmean(v)), per_seed=[float(x) for x in v], ci95=pct(boot[c][k]))
            if c != "base":
                row["diff_vs_base"] = float(np.nanmean(v) - np.nanmean(point["base"][k]))
                row["diff_vs_base_ci95"] = pct(boot[c][k] - boot["base"][k])
            out[c][k] = row
    out["GRPO-PPO"] = {k: dict(diff=out["GRPO"][k]["mean"] - out["PPO"][k]["mean"], ci95=pct(boot["GRPO"][k] - boot["PPO"][k]),
                               p_boot_le0=float(np.mean((boot["GRPO"][k] - boot["PPO"][k]) <= 0)))
                       for k in point["GRPO"]}
    return out


# ------------------------------------------------------------------ informative groups
def train_updates(pieces, key):
    """Concatenate train episodes of run pieces -> list of per-update episode lists (64 each)."""
    ups = {}
    for p in pieces:
        T = jl(os.path.join(RUNS, p, "train_episodes.jsonl"))
        segs = {}
        for t in T:
            segs.setdefault(t.get("resume_step", 0), []).append(t)
        for rs, eps in segs.items():
            assert len(eps) % 64 == 0, (p, rs, len(eps))
            for i in range(len(eps) // 64):
                ups[rs + i + 1] = eps[i * 64:(i + 1) * 64]  # later pieces override (resumed run)
    return [ups[u] for u in sorted(ups)], sorted(ups)


def informative(updates, key):
    frac, succ = [], []
    for eps in updates:
        g = {}
        if key == "block":  # RoboTwin: a group is 8 consecutive lines (same seed; seed values can collide across groups)
            for i, e in enumerate(eps):
                g.setdefault(i // 8, []).append(bool(e["success_once"]))
            assert all(len({e["seed"] for e in eps[b * 8:(b + 1) * 8]}) == 1 for b in range(8)), "block seed"
        else:
            for e in eps:
                g.setdefault(e[key], []).append(bool(e["success_once"]))
        assert len(g) == 8 and all(len(v) == 8 for v in g.values()), "group layout"
        frac.append(np.mean([0 < sum(v) < 8 for v in g.values()]))
        succ.append(np.mean([e["success_once"] for e in eps]))
    return np.array(frac), np.array(succ)


def held_out_curve_rt(pieces, base):
    """RoboTwin held-out once/end at update 0 (base), 9, 18, 27 (+36,45,54 for t065)."""
    pts = {0: (np.mean([v[0] for v in base.values()]), np.mean([v[1] for v in base.values()]))}
    for p in pieces:
        for x in jl(os.path.join(RUNS, p, "eval_episodes.jsonl")):
            pts.setdefault(("acc", x["resume_step"] + 9), []).append((x["success_once"], x["success_at_end"]))
    for k in [k for k in pts if isinstance(k, tuple)]:
        v = np.array(pts.pop(k), float)
        assert len(v) == 128, (pieces, k, len(v))
        pts[k[1]] = (v[:, 0].mean(), v[:, 1].mean())
    return {u: pts[u] for u in sorted(pts)}


# ------------------------------------------------------------------ cost
def parse_stdout(run):
    s = open(os.path.join(RUNS, run, "stdout.log"), errors="ignore").read()
    blocks = s.split("Metric Table")[1:]
    rows = []
    for b in blocks:
        def g(pat):
            m = re.search(pat, b)
            return float(m.group(1)) if m else np.nan
        rows.append(dict(step=g(r"[│\s]step=([\d.]+)"), rollout=g(r"generate_rollouts=([\d.]+)"),
                         actor_training=g(r"[│\s]actor_training=([\d.]+)"), cal_adv=g(r"cal_adv_and_returns=([\d.]+)"),
                         rollout_predict=g(r"rollout/predict=([\d.]+)"), env_reset_bootstrap=g(r"env/env/bootstrap_step=([\d.]+)"),
                         env_interact=g(r"env/env_interact_step=([\d.]+)")))
    return rows, s.count("reset error")


def segments_wall(run):
    p = os.path.join(RUNS, run, "segments.txt")
    if not os.path.exists(p):
        return None
    from datetime import datetime
    ts = [datetime.fromisoformat(m) for m in re.findall(r"\(([\d\-T:+]+)\)", open(p).read())]
    return (ts[-1] - ts[0]).total_seconds() if len(ts) >= 2 else None


def vram_peak(run):
    p = os.path.join(RUNS, run, "vram_trace.txt")
    tot, pid = 0, 0
    for line in open(p):
        f = line.split()
        if len(f) < 2:
            continue
        try:
            tot = max(tot, int(f[1]))
        except ValueError:
            continue
        s = 0
        for x in f[2:]:
            if "," in x:
                try:
                    s += int(x.split(",")[1])
                except ValueError:
                    pass
        pid = max(pid, s)
    torch_peak = None
    mp = os.path.join(RUNS, run, "mem.jsonl")
    if os.path.exists(mp):
        torch_peak = max(x.get("peak", 0) for x in jl(mp))
    return dict(gpu_total_peak_mib=tot, run_pids_peak_mib=pid, env_worker_torch_peak_mib=torch_peak)


def param_counts(run):
    try:
        import torch
    except ImportError:
        return None
    cands = glob.glob(f"/workspace/data0/t0*/ckpt/{run}/rlinf_logs/{run}/checkpoints/global_step_*/actor/model_state_dict/full_weights.pt")
    cands += glob.glob(f"{RUNS}/{run}/rlinf_logs/{run}/checkpoints/global_step_*/actor/model_state_dict/full_weights.pt")
    if not cands:
        return None
    p = max(cands, key=lambda x: int(re.search(r"global_step_(\d+)", x).group(1)))
    sd = torch.load(p, map_location="cpu", weights_only=False)
    tot = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    val = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and "value" in k)
    return dict(ckpt=p, total=int(tot), value_head=int(val), actor=int(tot - val))


def cost_row(run, G, extra=()):
    st, n_reset_err = parse_stdout(run)
    step = np.array([r["step"] for r in st], float)
    act = np.array([r["actor_training"] for r in st], float)
    roll = np.array([r["rollout"] for r in st], float)
    row = dict(run=run, gpu_h=G.get(run), gpu_h_extra={x: G.get(x) for x in extra},
               n_updates_logged=len(st), step_s_mean=float(np.nanmean(step)), step_s_median=float(np.nanmedian(step)),
               rollout_s_mean=float(np.nanmean(roll)), actor_training_s_mean=float(np.nanmean(act)),
               actor_training_frac=float(np.nanmean(act / step)), segments_wall_s=segments_wall(run),
               env_reset_bootstrap_s_mean=float(np.nanmean([r["env_reset_bootstrap"] for r in st])),
               env_interact_s_mean=float(np.nanmean([r["env_interact"] for r in st])),
               rollout_predict_s_mean=float(np.nanmean([r["rollout_predict"] for r in st])),
               reset_error_lines=n_reset_err)
    row.update(vram_peak(run))
    if not row["gpu_total_peak_mib"]:  # ManiSkill traces have no per-pid columns: use metrics.json
        m = json.load(open(os.path.join(RUNS, run, "metrics.json")))
        row["gpu_total_peak_mib"] = row["run_pids_peak_mib"] = m.get("peak_vram_mib_gpu_total")
    pc = param_counts(run)
    if pc:
        row["params"] = pc
    return row


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t066")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    G = gpu_h_table()
    S = dict(task="T066", note=__doc__.strip().splitlines()[0])

    # ---- Q1 paired comparisons
    rtb = rt_base()
    S["paired"] = {
        "robotwin_u27": paired_compare("RoboTwin adjust_bottle π0.5, update 27", RT27, lambda r: rt_eval(r, 27), rtb, rng, a.n_boot),
        "robotwin_u54": paired_compare("RoboTwin adjust_bottle π0.5, update 54", RT54, lambda r: rt_eval(r, 54), rtb, rng, a.n_boot),
        "maniskill_012M": paired_compare("ManiSkill PutOnPlate π0.5, ~0.12M steps (27 upd), 128 eid × rep0", MS12, ms_old, ms_old_b0(), rng, a.n_boot),
        "maniskill_029M": paired_compare("ManiSkill PutOnPlate π0.5, ~0.29M steps (66 upd), 128 eid × 2 reps", MS29, ms_new, ms_new_b0(), rng, a.n_boot),
    }
    # extra: RoboTwin 54 vs 27 within algorithm (same seeds)
    w = {}
    for c in ALGOS:
        d27 = [rt_eval(r, 27) for r in RT27[c]]
        d54 = [rt_eval(r, 54) for r in RT54[c]]
        w[c] = {k: float(np.mean([np.mean([d54[i][u][j] for u in d54[i]]) - np.mean([d27[i][u][j] for u in d27[i]]) for i in range(3)]))
                for j, k in enumerate(KEYS)}
    S["robotwin_54_minus_27"] = w

    # ---- Q2 cost
    cost = {"robotwin_u27": {c: [cost_row(r, G) for r in RT27[c]] for c in ALGOS},
            "robotwin_u54_ext": {c: [cost_row(r, G) for r in RT54[c]] for c in ALGOS},
            "robotwin_grpo_ablation": [cost_row(r, G, ABL_EXTRA.get(r, ())) for r in ["t060-grpo-sig25-s0", "t062-grpo-sig25-s1", "t060-grpo-sig05-s0",
                                                                 "t062-grpo-sig05-s1-r1", "t062-grpo-alpha05-s0", "t062-grpo-alpha2-s0-r1",
                                                                 "t063-pi0-grpo-s0"]],
            "maniskill_029M": {c: [cost_row(r, G, MS29_EXTRA_GPUH.get(r, ())) for r in MS29[c]] for c in ALGOS},
            "maniskill_012M": {c: [cost_row(r, G) for r in MS12[c]] for c in ALGOS}}
    agg = {}
    for k in ("robotwin_u27", "robotwin_u54_ext", "maniskill_029M", "maniskill_012M"):
        agg[k] = {}
        for c in ALGOS:
            rows = cost[k][c]
            def m(f):
                v = np.array([f(r) for r in rows], float)
                return dict(mean=float(np.nanmean(v)), min=float(np.nanmin(v)), max=float(np.nanmax(v)))
            agg[k][c] = dict(gpu_h=m(lambda r: (r["gpu_h"] or np.nan) + sum(x or 0 for x in r["gpu_h_extra"].values())),
                             step_s=m(lambda r: r["step_s_mean"]), rollout_s=m(lambda r: r["rollout_s_mean"]),
                             actor_training_s=m(lambda r: r["actor_training_s_mean"]),
                             actor_training_frac=m(lambda r: r["actor_training_frac"]),
                             env_reset_bootstrap_s=m(lambda r: r["env_reset_bootstrap_s_mean"]),
                             env_interact_s=m(lambda r: r["env_interact_s_mean"]),
                             rollout_predict_s=m(lambda r: r["rollout_predict_s_mean"]),
                             reset_error_lines=m(lambda r: r["reset_error_lines"]),
                             run_pids_peak_mib=m(lambda r: r["run_pids_peak_mib"]),
                             gpu_total_peak_mib=m(lambda r: r["gpu_total_peak_mib"]),
                             env_worker_torch_peak_mib=m(lambda r: r["env_worker_torch_peak_mib"] if r["env_worker_torch_peak_mib"] is not None else np.nan),
                             params=next((r["params"] for r in rows if "params" in r), None))
    cost["agg"] = agg
    S["cost"] = cost

    # ---- Q3 informative groups
    inf = {}
    for cond, runs in RT_GRPO_COND.items():
        base = rt_base(RT_BASE_PI0) if "π0" in cond else rtb
        per = []
        for pieces in runs:
            ups, idx = train_updates(pieces, "seed")
            f, s = informative(ups, "block")
            cur = held_out_curve_rt(pieces, base)
            per.append(dict(pieces=pieces, updates=idx, informative=f.tolist(), train_once=s.tolist(),
                            informative_mean=float(f.mean()), train_once_mean=float(s.mean()),
                            heldout_once={str(u): float(v[0]) for u, v in cur.items()},
                            heldout_end={str(u): float(v[1]) for u, v in cur.items()}))
        inf[cond] = dict(runs=per, informative_mean=float(np.mean([p["informative_mean"] for p in per])),
                         informative_min=float(np.min([p["informative_mean"] for p in per])),
                         informative_max=float(np.max([p["informative_mean"] for p in per])),
                         train_once_mean=float(np.mean([p["train_once_mean"] for p in per])))
    for cond, runs in MS_GRPO_COND.items():
        per = []
        for pieces in runs:
            T = jl(os.path.join(RUNS, pieces[0], "train_episodes.jsonl"))
            ups = [T[i * 64:(i + 1) * 64] for i in range(len(T) // 64)]
            f, s = informative(ups, "eid")
            m = json.load(open(os.path.join(RUNS, pieces[0], "metrics.json")))
            chk = None
            if "train_per_update" in m and "zero_adv_group_frac" in m["train_per_update"][0]:
                z = np.array([u["zero_adv_group_frac"] for u in m["train_per_update"]])
                chk = float(np.max(np.abs((1 - z) - f)))
            per.append(dict(pieces=pieces, informative=f.tolist(), train_once=s.tolist(), informative_mean=float(f.mean()),
                            train_once_mean=float(s.mean()), max_abs_diff_vs_t050_zero_adv=chk))
        inf[cond] = dict(runs=per, informative_mean=float(np.mean([p["informative_mean"] for p in per])),
                         informative_min=float(np.min([p["informative_mean"] for p in per])),
                         informative_max=float(np.max([p["informative_mean"] for p in per])),
                         train_once_mean=float(np.mean([p["train_once_mean"] for p in per])))
    # learning speed vs informative fraction (RoboTwin, update 0-27 runs only)
    pts = []
    for cond, d in inf.items():
        if cond.startswith("ManiSkill") or "28–54" in cond:
            continue
        for p in d["runs"]:
            h = p["heldout_once"]
            pts.append(dict(cond=cond, run=p["pieces"][-1], informative_0_27=p["informative_mean"],
                            informative_0_9=float(np.mean(p["informative"][:9])),
                            d_once_9=h["9"] - h["0"], d_once_27=h["27"] - h["0"], slope_0_27=(h["27"] - h["0"]) / 27))
    xs = np.array([p["informative_0_27"] for p in pts]); y9 = np.array([p["d_once_9"] for p in pts]); y27 = np.array([p["d_once_27"] for p in pts])
    S["informative_groups"] = dict(definition="RoboTwin: group = 8 consecutive train lines (one seed) inside one update (line//64 per segment), "
                                              "8 groups × 8; ManiSkill: group = same `eid` inside one update; informative = "
                                              "success_once not all equal. PPO runs have no seed groups (distinct seeds).",
                                   conditions=inf, speed_points=pts,
                                   pearson_inf_vs_dOnce9=float(np.corrcoef(xs, y9)[0, 1]),
                                   pearson_inf_vs_dOnce27=float(np.corrcoef(xs, y27)[0, 1]), n_points=len(pts))

    # ---- Q4 curves
    cur = {}
    for c in ALGOS:
        rows = []
        for r27, r54 in zip(RT27[c], RT54[c]):
            h = held_out_curve_rt([r27, r54], rtb)
            rows.append(h)
        ups = sorted(rows[0])
        cur.setdefault("robotwin", {})[c] = {k: dict(update=ups, per_seed=[[float(h[u][j]) for u in ups] for h in rows])
                                             for j, k in enumerate(KEYS)}
        ms = [json.load(open(os.path.join(RUNS, r, "metrics.json"))) for r in MS29[c]]
        ups = [p["update"] for p in ms[0]["eval_curve"]]
        cur.setdefault("maniskill_029M", {})[c] = {k: dict(update=ups, env_steps_mean=np.mean([[p["env_steps"] for p in m["eval_curve"]] for m in ms], 0).tolist(),
                                                           per_seed=[[p[KEYS[k]] for p in m["eval_curve"]] for m in ms]) for k in KEYS}
        ms = [json.load(open(os.path.join(RUNS, r, "metrics.json"))) for r in MS12[c]]
        cur.setdefault("maniskill_012M", {})[c] = {k: dict(env_steps_mean=np.mean([[p["env_steps"] for p in m["eval_curve"]] for m in ms], 0).tolist(),
                                                           per_seed=[[p[KEYS[k]] for p in m["eval_curve"]] for m in ms]) for k in KEYS}
    for dom in cur.values():
        for c in ALGOS:
            for k in KEYS:
                v = np.array(dom[c][k]["per_seed"], float)
                dom[c][k].update(mean=v.mean(0).tolist(), min=v.min(0).tolist(), max=v.max(0).tolist())
    S["curves"] = cur

    json.dump(S, open(os.path.join(a.out, "t066_stats.json"), "w"), indent=1, ensure_ascii=False,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))
    figures(S, a.out)
    print("wrote", a.out)


# ------------------------------------------------------------------ figures
COL = {"GRPO": "#257de0", "PPO": "#f47230"}
SIG_COL = {"logσ −2.5": "#9ec5f0", "logσ −1.5": "#257de0", "logσ −0.5": "#0b3d7a"}  # one hue, light -> dark
OTHER_MK = {"α×0.5": "s", "α×2": "D", "π0 base": "^"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e4e4", lw=0.6)
    ax.tick_params(labelsize=8)


def figures(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "font.family": "DejaVu Sans"})

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---- fig_grpo_vs_ppo_curves: rows once/end, cols ManiSkill / RoboTwin
    cv = S["curves"]
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 5.4))
    for j, (dom, title) in enumerate([("maniskill_029M", "ManiSkill PutOnPlate π0.5 (T050, 66 upd ≈ 0.29M steps)"),
                                      ("robotwin", "RoboTwin adjust_bottle π0.5 (T059–T062 + T065)")]):
        for i, k in enumerate(KEYS):
            ax = axs[i, j]
            for c in ALGOS:
                d = cv[dom][c][k]
                x = np.array(d["env_steps_mean"]) / 1e3 if dom.startswith("maniskill") else np.array(d["update"])
                ax.fill_between(x, d["min"], d["max"], color=COL[c], alpha=0.15, lw=0)
                ax.plot(x, d["mean"], color=COL[c], lw=2, marker="o", ms=4, label=f"{c} (3 seeds, mean; band = min–max)")
            _style(ax)
            if i == 0:
                ax.set_title(title)
            ax.set_ylabel(f"held-out success_{k}")
            ax.set_xlabel("env steps (×10³, mean over seeds)" if dom.startswith("maniskill") else "update (64 train episodes each)")
    axs[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("GRPO vs PPO sample efficiency — point at 0 = base policy (residual 0)", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_grpo_vs_ppo_curves")

    # ---- fig_informative_groups
    inf = S["informative_groups"]["conditions"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    for cond, col in SIG_COL.items():
        F = np.array([r["informative"] for r in inf[cond]["runs"]])
        x = np.arange(1, F.shape[1] + 1)
        mu = F.mean(0)
        k = 3
        sm = np.convolve(mu, np.ones(k) / k, mode="valid")
        ax.plot(x, mu, color=col, lw=0.8, alpha=0.35)
        ax.plot(x[k // 2: -(k // 2)], sm, color=col, lw=2, label=f"{cond} (n={len(F)}, mean {mu.mean():.2f})")
    _style(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("update")
    ax.set_ylabel("informative-group fraction\n(8 groups/update, success_once not all equal)")
    ax.set_title("GRPO training signal per update (RoboTwin π0.5)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax = axs[1]
    for p in S["informative_groups"]["speed_points"]:
        col = SIG_COL.get(p["cond"], "#777777")
        mk = OTHER_MK.get(p["cond"], "o")
        ax.scatter(p["informative_0_27"], p["d_once_9"], s=36, color=col, marker=mk, edgecolor="white", lw=1, zorder=3)
        ax.scatter(p["informative_0_27"], p["d_once_27"], s=36, facecolor="none", edgecolor=col, marker=mk, lw=1.2, zorder=3)
        ax.plot([p["informative_0_27"]] * 2, [p["d_once_9"], p["d_once_27"]], color=col, lw=0.6, alpha=0.6)
    for cond, mk in OTHER_MK.items():
        ax.scatter([], [], color="#777777", marker=mk, label=cond)
    ax.scatter([], [], color="#444444", marker="o", label="filled: Δonce at upd 9")
    ax.scatter([], [], facecolor="none", edgecolor="#444444", marker="o", label="hollow: Δonce at upd 27")
    ax.axhline(0, color="#bbbbbb", lw=0.6)
    _style(ax)
    ax.set_xlabel("mean informative-group fraction, updates 1–27")
    ax.set_ylabel("held-out once − base (128 seeds)")
    ax.set_title(f"signal vs learning speed (r9={S['informative_groups']['pearson_inf_vs_dOnce9']:+.2f}, "
                 f"r27={S['informative_groups']['pearson_inf_vs_dOnce27']:+.2f}, n={S['informative_groups']['n_points']})")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_informative_groups")


if __name__ == "__main__":
    main()
