"""T076: RoboTwin CIs of the report re-computed with a scene-level cluster bootstrap (no new rollouts, CPU only).

  CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I analysis/t076_scene_ci.py --out /outputs/StochRL/t076

Why: RoboTwin replaces an unstable scene with seed+1, +2, ... (vector_env.SubEnv.reset). T075 showed that 26 of the
128 adjust_bottle held-out seeds move to a seed that is already in the list, so the 128 episodes cover 102 distinct
scenes. The existing scripts resample the 128 episodes independently. Here episodes that share a scene are resampled
together (cluster bootstrap); everything else is unchanged.

How (the original scripts are NOT modified):
1. The original summary scripts are read from their pinned commits (`git show <sha>:<path>`, see OLD) into a temp dir
   and imported from there: t070_summary (pi0.5 main / sigma / alpha / G), t071_summary (+ t069_summary; pi0 main),
   t072_summary (+ t068_summary; OFT).
2. Each script's main() is run three times into temp dirs:
   - orig : unchanged -> "existing-method reproduction"
   - ident: the episode resampling functions are replaced IN MEMORY by cluster versions, with every episode its own
            cluster. The cluster version draws rng.integers(0, K, shape + (K,)) exactly where the original draws its
            episode indices, so with K = 128 singleton clusters it consumes the random stream identically and must
            reproduce orig (asserted, up to float summation order; reported as max |diff|).
   - scene: the same cluster functions with the real scene map (K = 102 for adjust_bottle).
   Replaced functions: t070 group_conds / paired_single (episode draw shared by all runs of a replicate, seeds
   resampled per condition, GRPO-PPO and sigma seed-paired), t069 two_stage (nested: an independent episode draw per
   drawn seed, as in the original), t068 boot_ci / two_stage_ci. A replicate's mean is the episode-weighted mean over
   the drawn clusters (sum of drawn episodes / number of drawn episodes), so the point estimates are unchanged.
   10,000 replicates, percentile 95 %, the original rng seeds and call order (t070 default_rng(0), t071 default_rng(30)
   for step 30, t072 default_rng(0)).
3. Scene maps (requested seed -> actual scene seed) from the reset warnings in stdout, with T075's parser
   (analysis/t075_seed_groups.py: segments_chains / eval_scene_map), over every run piece that enters a CI plus the
   pi0.5 base eval. OFT tasks: every OFT run's stdout (and /outputs/StochRL/t061/logs) is scanned for reset warnings.
4. Figure 2 (variance decomposition): the 16 RoboTwin initial states are mapped to scenes from the decomposition
   logs; Shapley / interaction CIs are recomputed as in the fact-check decomp.py (state bootstrap, default_rng(0),
   10,000) with states grouped by scene.
5. Every RoboTwin CI string of the report main.tex is parsed and compared with orig and scene.
Outputs (--out): ci_compare.csv, ci_compare.md, scene_map_adjust_bottle.json, scene_map_place_container_plate.json,
scene_map_handover_block.json, scene_map_decomp16.json, t076_results.json
"""
import argparse
import collections
import contextlib
import csv
import importlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import t075_seed_groups as t75  # noqa: E402

RUNS = Path("/outputs/StochRL/runs")
MAIN_TEX = Path("/outputs/StochRL/report/neurips/main.tex")
NB = 10000
OLD = {  # module -> (commit, path); commits = origin/exp/u30-pi05, u30-pi0, u30-oft heads on 2026-12-13
    "t070_summary": ("eda3e9fb262ebdc6484dedba08f512b787af204d", "vla_residual/t070_summary.py"),
    "t069_summary": ("3be13eb4db2d955ca41ac44530f8620157f7874e", "vla_residual/t069_summary.py"),
    "t071_summary": ("3be13eb4db2d955ca41ac44530f8620157f7874e", "vla_residual/t071_summary.py"),
    "t068_summary": ("e75514a20fcd41c33a4a88266437a9afa952188a", "vla_residual/t068_summary.py"),
    "t072_summary": ("e75514a20fcd41c33a4a88266437a9afa952188a", "vla_residual/t072_summary.py"),
}
# adjust_bottle run pieces whose held-out eval enters a reported CI (+ the pi0.5 base eval, which has a stdout.log)
AB_PIECES = [
    "t059-adjust_bottle-grpo-s0", "t060-grpo-s1", "t060-grpo-s2", "t059-adjust_bottle-ppo-s0", "t062-ppo-s1",
    "t062-ppo-s2", *[f"t070-pi05-{a}-s{s}-u30eval" for a in ("grpo", "ppo") for s in range(3)],
    "t060-grpo-sig25-s0", "t062-grpo-sig25-s1", "t060-grpo-sig05-s0", "t062-grpo-sig05-s1", "t062-grpo-sig05-s1-r1",
    "t062-grpo-alpha05-s0", "t062-grpo-alpha2-s0", "t062-grpo-alpha2-s0-r1", "t067-grpo-g4-s0", "t067-grpo-g16-s0",
    *[f"t070-grpo-{n}-u30" for n in ("sig25-s0", "sig25-s1", "sig05-s0", "sig05-s1", "alpha05-s0", "alpha2-s0",
                                      "g4-s0", "g16-s0")],
    "t063-pi0-grpo-s0", "t069-pi0-grpo-s1", "t069-pi0-grpo-s2", *[f"t069-pi0-ppo-s{s}" for s in range(3)],
    *[f"t071-pi0-{a}-s{s}-u30" for a in ("grpo", "ppo") for s in range(3)],
    "/outputs/StochRL/t059/base",
]
OFT_GLOBS = ["t061-place_container_plate-grpo-s0*", "t068-oft-pcp-grpo-s*", "t072-oft-pcp-grpo-s*",
             "t061-handover_block-grpo-s0*", "t072-oft-hb-grpo-s*"]
OFT_BASE = {"place_container_plate": "/outputs/StochRL/t061/base/episodes_pcp_direct.jsonl",
            "handover_block": "/outputs/StochRL/t061/base/episodes_hb_direct.jsonl"}
DECOMP = [  # Figure 2 RoboTwin rows: (label, episodes, log with the reset warnings or None)
    ("RoboTwin pi0.5 before training", "/outputs/StochRL/t060/decomp/init/episodes.jsonl", None),
    ("RoboTwin pi0.5 after 30 updates", "/outputs/StochRL/t073/decomp/grpo30/episodes.jsonl",
     "/outputs/StochRL/t073/decomp/grpo30_stdout.log"),
    ("RoboTwin pi0 before training", "/outputs/StochRL/t063/decomp/init/episodes.jsonl",
     "/outputs/StochRL/t063/decomp_init.log"),
]


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


# ------------------------------------------------------------------------------------------------ cluster resampler
class Clusters:
    """Episodes (in the scripts' sorted requested-seed order) -> scene clusters."""

    def __init__(self, seeds, scene_of):
        self.seeds = list(seeds)
        scenes = list(dict.fromkeys(scene_of[s] for s in self.seeds))  # first-appearance order: with singleton
        pos = {c: i for i, c in enumerate(scenes)}                      # clusters the draw = the original index draw
        self.cid = np.array([pos[scene_of[s]] for s in self.seeds])
        self.K, self.n = len(scenes), len(self.seeds)

    def weights(self, rng, shape):
        """Draw K clusters with replacement per replicate (one rng.integers call of shape + (K,)) -> episode weights
        shape + (n,) = how often each episode's cluster was drawn."""
        idx = rng.integers(0, self.K, tuple(shape) + (self.K,))
        flat = idx.reshape(-1, self.K)
        r = flat.shape[0]
        cnt = np.bincount((flat + self.K * np.arange(r)[:, None]).ravel(), minlength=r * self.K).reshape(r, self.K)
        return cnt[:, self.cid].astype(float).reshape(tuple(shape) + (self.n,))


CL = {"cur": None}


def wmean(X, W):
    """weighted mean over the last axis (and any extra axes summed): X, W broadcastable, returns over leading axis."""
    ax = tuple(range(1, W.ndim))
    return (X * W).sum(ax) / W.sum(ax)


# ---- t070 replacements (same code as t070_summary.group_conds / paired_single except the episode draw)
def make_t070(m):
    def group_conds(conds, base, step, rng, pair=None):
        seeds = sorted(base)
        cl = CL["cur"]
        assert cl.seeds == seeds
        W = cl.weights(rng, (m.NB,))                                          # replaces EI
        nseed = {c: len(r) for c, r in conds.items()}
        SI = {c: rng.integers(0, n, (m.NB, n)) for c, n in nseed.items()}
        if pair:
            assert nseed[pair[0]] == nseed[pair[1]]
            SI[pair[1]] = SI[pair[0]]
        out = {}
        for j, k in enumerate(m.KEYS):
            B = np.array([base[s][j] for s in seeds], float)
            bb = wmean(B[None, :], W)
            boot = {}
            for c, runs in conds.items():
                M = m.mat(runs, step, seeds, j)
                bm = wmean(M[SI[c]].mean(1), W)
                boot[c] = bm
                out.setdefault(c, {})[k] = dict(mean=round(float(M.mean()), 4), per_seed=[round(float(v), 4) for v in M.mean(1)],
                                                ci95=m.pct(bm), base=round(float(B.mean()), 4),
                                                diff_vs_base=round(float(M.mean() - B.mean()), 4), diff_vs_base_ci95=m.pct(bm - bb))
            if pair:
                a, b_ = pair
                d = boot[a] - boot[b_]
                out.setdefault(f"{a}-{b_}", {})[k] = dict(diff=round(out[a][k]["mean"] - out[b_][k]["mean"], 4), ci95=m.pct(d),
                                                           p_boot_le0=round(float(np.mean(d <= 0)), 4))
        return out

    def paired_single(run, ref, step, base, rng):
        seeds = sorted(base)
        cl = CL["cur"]
        assert cl.seeds == seeds
        W = cl.weights(rng, (m.NB,))
        out = {}
        for j, k in enumerate(m.KEYS):
            x = np.array([run["evals"][step][s][j] for s in seeds], float)
            y = np.array([ref["evals"][step][s][j] for s in seeds], float)
            b = np.array([base[s][j] for s in seeds], float)
            d = x - y
            out[k] = dict(run=round(float(x.mean()), 4), ref=round(float(y.mean()), 4), diff=round(float(d.mean()), 4),
                          ci95=m.pct(wmean(d[None, :], W)), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                          diff_vs_base=round(float((x - b).mean()), 4), diff_vs_base_ci95=m.pct(wmean((x - b)[None, :], W)),
                          base_success_lost=int(((b == 1) & (x == 0)).sum()), base_fail_gained=int(((b == 0) & (x == 1)).sum()),
                          ref_base_success_lost=int(((b == 1) & (y == 0)).sum()))
        return out

    return dict(group_conds=group_conds, paired_single=paired_single)


# ---- t069 replacement (two_stage, nested: independent episode draw per drawn seed)
def make_t069(m):
    def two_stage(mats, rng):
        M = np.asarray(mats, float)
        S, E = M.shape
        cl = CL["cur"]
        assert cl.n == E
        si = rng.integers(0, S, (m.NB, S))
        W = cl.weights(rng, (m.NB, S))                                         # replaces ei (NB, S, E)
        bs = wmean(M[si], W)
        return dict(mean=round(float(M.mean()), 4), ci95=m.q(bs), per_seed=[round(float(v), 4) for v in M.mean(1)])

    return dict(two_stage=two_stage)


# ---- t068 replacements (boot_ci, two_stage_ci)
def make_t068(m):
    def boot_ci(x, B, rng):
        x = np.asarray(x, float)
        cl = CL["cur"]
        assert cl.n == len(x)
        mm = wmean(x[None, :], cl.weights(rng, (B,)))
        return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]

    def two_stage_ci(D, B, rng, shared=True):
        S, N = D.shape
        cl = CL["cur"]
        assert cl.n == N
        si = rng.integers(0, S, size=(B, S))
        if shared:
            mm = wmean(D[si].mean(1), cl.weights(rng, (B,)))
        else:
            mm = wmean(D[si], cl.weights(rng, (B, S)))
        return [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))]

    return dict(boot_ci=boot_ci, two_stage_ci=two_stage_ci)


# ------------------------------------------------------------------------------------------------ old scripts
def fetch_old(tmp):
    Path(tmp).mkdir(parents=True, exist_ok=True)
    for name, (sha, path) in OLD.items():
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], check=True, capture_output=True,
                             text=True).stdout
        (Path(tmp) / f"{name}.py").write_text(src)
    sys.path.insert(0, str(tmp))
    return {n: importlib.import_module(n) for n in OLD}


@contextlib.contextmanager
def patched(mod, repl):
    orig = {k: getattr(mod, k) for k in repl}
    for k, v in repl.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in orig.items():
            setattr(mod, k, v)


def run_main(mod, argv, out):
    sys.argv = [mod.__file__, "--out", str(out), *argv]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    return json.loads((Path(out) / "summary.json").read_text()), buf.getvalue()


def max_leaf_diff(a, b, path=""):
    """max |a-b| over numeric leaves; raises on structural differences."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        # p_boot_le0 = mean(d <= 0) flips on exact-zero ties under a different float summation order (not reported)
        return max([max_leaf_diff(a[k], b[k], f"{path}/{k}") for k in a if k != "p_boot_le0"] or [0.0])
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        return max([max_leaf_diff(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))] or [0.0])
    if isinstance(a, bool) or a is None or isinstance(a, str):
        assert a == b, (path, a, b)
        return 0.0
    return abs(float(a) - float(b))


# ------------------------------------------------------------------------------------------------ scene maps
def scene_map_adjust_bottle():
    e = t75.eval_scene_map(AB_PIECES)
    assert e["n_inconsistent"] == 0 and e["moved_in_every_eval"], e
    req = sorted({int(x["seed"]) for x in jl("/outputs/StochRL/t059/base/eval_episodes.jsonl")})
    assert len(req) == 128
    mp = {s: int(e["moved"][str(s)][0]) if str(s) in e["moved"] else s for s in req}
    # cross-check with T075's own map
    t075 = json.load(open("/outputs/StochRL/t075/seed_groups.json"))["heldout_eval_scenes"]
    assert {int(k): v[0] for k, v in t075["moved"].items()} == {s: a for s, a in mp.items() if a != s}
    # every run / base used in a CI evaluates exactly these 128 requested seeds
    pi0_base = sorted({int(x["seed"]) for x in jl("/outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl")})
    assert pi0_base == req
    groups = collections.defaultdict(list)
    for s, a in mp.items():
        groups[a].append(s)
    return dict(task="adjust_bottle", n_requested=128, n_scenes=len(groups), n_moved=sum(a != s for s, a in mp.items()),
                n_evals_scanned=e["n_evals_scanned"], pieces_scanned=AB_PIECES,
                note="requested held-out seed -> actual scene seed (last failed reset seed + 1); identical in every "
                     "scanned eval. The pi0 base eval (t063/base_rlinf) has no stdout log; it uses the same 128 "
                     "requested seeds and scene stability is a function of the seed (T075).",
                map={str(s): a for s, a in mp.items()},
                shared_scenes={str(a): v for a, v in sorted(groups.items()) if len(v) > 1})


def scene_map_oft():
    out = {}
    dirs = sorted({p for g in OFT_GLOBS for p in RUNS.glob(g)})
    logs = [d / "stdout.log" for d in dirs if (d / "stdout.log").exists()]
    logs += sorted(Path("/outputs/StochRL/t061/logs").glob("*"))
    n_warn, n_env_lines = 0, 0
    for f in logs:
        for line in open(f, errors="ignore"):
            if "reset error with seed" in line:
                n_warn += 1
            if "EnvGroup" in line:
                n_env_lines += 1
    for task, bf in OFT_BASE.items():
        req = sorted({int(x["seed"]) for x in jl(bf)})
        assert len(req) == 128
        out[task] = dict(task=task, n_requested=128, n_scenes=128 if n_warn == 0 else None, n_moved=0 if n_warn == 0 else None,
                         logs_scanned=[str(x) for x in logs], n_reset_warnings=n_warn, n_env_worker_lines=n_env_lines,
                         note="No 'reset error with seed' warning in any OFT run log or T061 base log (train or eval), "
                              "although the env-worker output (same vector_env.SubEnv.reset, DR rand) is captured "
                              "there. -> every requested held-out seed is its own scene (identity map).",
                         map={str(s): s for s in req} if n_warn == 0 else None)
    return out


def scene_map_decomp():
    rows = {}
    seeds = None
    for label, ep, log in DECOMP:
        s = sorted({int(x["seed"]) for x in jl(ep)})
        assert seeds is None or s == seeds
        seeds = s
        if log is None:
            continue
        mv = collections.defaultdict(set)
        for line in open(log, errors="ignore"):
            m = t75.WARN.search(line)
            if m:
                mv[int(m.group(2))].add(int(m.group(3)))
        # chains: a seed that fails moves to +1; follow while the next one also failed
        mp = {}
        for x in s:
            y = x
            while y in mv:
                y += 1
            mp[x] = y
        rows[label] = dict(log=log, map={str(k): v for k, v in mp.items()})
    maps = [r["map"] for r in rows.values()]
    assert all(m_ == maps[0] for m_ in maps)
    mp = {int(k): v for k, v in maps[0].items()}
    return dict(states=seeds, map={str(k): v for k, v in mp.items()}, n_states=len(seeds), n_scenes=len(set(mp.values())),
                moved={str(k): v for k, v in mp.items() if k != v},
                overlap_with_state_list=sorted({v for k, v in mp.items() if k != v} & set(seeds)),
                logs=[r["log"] for r in rows.values()],
                note="t060 decomp (pi0.5 before training) has no stdout log; the two logged runs (t073 grpo30, t063 "
                     "init) use the same 16 states and give the same map, and scene stability is a function of the seed.")


def decomp_ci(scene_of):
    """= fact-check decomp.py for the RoboTwin rows, states resampled by scene cluster (default_rng(0), 10,000)."""
    res = {}
    for label, path, _ in DECOMP:
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in jl(path):
            if r["cond"] in "ABCD" and len(r["cond"]) == 1:
                by[r["cond"]][r["seed"]].append(int(bool(r["once"])))
        states = [s for s in by["A"] if all(len(by[c][s]) == 8 for c in "ABCD")]
        s2 = {c: np.array([by[c][s] for s in states], float).var(1, ddof=1) for c in "ABCD"}
        out = {}
        for mode, smap in (("orig", {s: s for s in states}), ("scene", scene_of)):
            cl = Clusters(states, smap)
            rng = np.random.default_rng(0)
            W = cl.weights(rng, (NB,))
            m = {c: wmean(s2[c][None, :], W) for c in "ABCD"}
            A, B, C, D = (m[c] for c in "ABCD")
            st = {"inter": A - B - C + D, "phi_eps": ((B - D) + (A - C)) / 2, "phi_xi": ((C - D) + (A - B)) / 2}
            pt = {c: s2[c].mean() for c in "ABCD"}
            ptv = {"inter": pt["A"] - pt["B"] - pt["C"] + pt["D"], "phi_eps": ((pt["B"] - pt["D"]) + (pt["A"] - pt["C"])) / 2,
                   "phi_xi": ((pt["C"] - pt["D"]) + (pt["A"] - pt["B"])) / 2}
            out[mode] = {k: dict(point=float(ptv[k]), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
                         for k, v in st.items()}
            out[mode]["n_clusters"] = cl.K
        res[label] = dict(n_states=len(states), **out)
    # orig must equal the fact-check decomp.py (independent EI draw) -> recompute it literally for one check
    return res


def decomp_literal_check(label_path):
    """literal decomp.py bootstrap (EI = rng.integers(0, n, (NB, n)), index means) for comparison."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in jl(label_path):
        if r["cond"] in "ABCD" and len(r["cond"]) == 1:
            by[r["cond"]][r["seed"]].append(int(bool(r["once"])))
    states = [s for s in by["A"] if all(len(by[c][s]) == 8 for c in "ABCD")]
    s2 = {c: np.array([by[c][s] for s in states], float).var(1, ddof=1) for c in "ABCD"}
    n = len(states)
    EI = np.random.default_rng(0).integers(0, n, (NB, n))
    m = {c: s2[c][EI].mean(1) for c in "ABCD"}
    A, B, C, D = (m[c] for c in "ABCD")
    st = {"inter": A - B - C + D, "phi_eps": ((B - D) + (A - C)) / 2, "phi_xi": ((C - D) + (A - B)) / 2}
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in st.items()}


# ------------------------------------------------------------------------------------------------ report items
NUM = r"[+\-−]?\d\.\d{3}"
CI_RE = re.compile(rf"({NUM})\}}?\$?\s*\$?\[\$?({NUM})\$?,\s*\$?({NUM})\$?\]")


def fnum(s):
    return float(s.replace("−", "-"))


def tex_items():
    """(id, label, line pattern, index of the CI on that line, source)"""
    S = lambda *k: ("t070", k)   # noqa: E731
    P = lambda *k: ("t071", k)   # noqa: E731
    return [
        ("tab2_pi05_grpo", "Table 2 RoboTwin π0.5 GRPO (3) Δonce vs base", r"\\pzf\{\} base & GRPO \(3\)", 0,
         S("main", "30", "GRPO", "once", ("diff_vs_base", "diff_vs_base_ci95"))),
        ("tab2_pi05_ppo", "Table 2 RoboTwin π0.5 PPO (3) Δonce vs base", r"\\pzf\{\} base & PPO \(3\)", 0,
         S("main", "30", "PPO", "once", ("diff_vs_base", "diff_vs_base_ci95"))),
        ("tab2_pi0_grpo", "Table 2 RoboTwin π0 GRPO (3) Δonce vs base", r"\\pz\{\} base\s+& GRPO \(3\)", 0,
         P("algo", "grpo", "30", "success_once", "diff_vs_base", ("mean", "ci95"))),
        ("tab2_pi0_ppo", "Table 2 RoboTwin π0 PPO (3) Δonce vs base", r"\\pz\{\} base\s+& PPO \(3\)", 0,
         P("algo", "ppo", "30", "success_once", "diff_vs_base", ("mean", "ci95"))),
        ("tab2_oft_pcp", "Table 2 OFT place_container_plate GRPO (3) Δonce vs base", r"place\\_container\\_plate\} & GRPO", 0,
         ("t072", ("mean3", "once@30", ("d", "ci_two_stage")))),
        ("tab2_oft_hb", "Table 2 OFT handover_block GRPO (1) Δonce vs base", r"handover\\_block\}\s+& GRPO", 0,
         ("t072hb", ())),
        ("tab3_sig25", "Table 3 log σ = −2.5 Δ vs default (2 seeds)", r"\\log\\sigma=-2\.5\$\s+&", 0,
         S("sigma", "-2.5", "30", "logσ -2.5-logσ -1.5", "once", ("diff", "ci95"))),
        ("tab3_sig05", "Table 3 log σ = −0.5 Δ vs default (2 seeds)", r"\\log\\sigma=-0\.5\$\s+&", 0,
         S("sigma", "-0.5", "30", "logσ -0.5-logσ -1.5", "once", ("diff", "ci95"))),
        ("tab3_alpha05", "Table 3 α×0.5 Δ vs default (seed 0)", r"\\alpha\\times0\.5\$\s+&", 0,
         S("alpha", "x0.5", "30", "once", ("diff", "ci95"))),
        ("tab3_alpha2", "Table 3 α×2 Δ vs default (seed 0)", r"\\alpha\\times2\$\s+&", 0,
         S("alpha", "x2", "30", "once", ("diff", "ci95"))),
        ("tab5_g4_u9", "Table 5 G=4 Δonce vs G=8, update 9", r"^\s*4 \(16\) &", 0, S("group_size", "4", "9", "once", ("diff", "ci95"))),
        ("tab5_g4_u30", "Table 5 G=4 Δonce vs G=8, update 30", r"^\s*4 \(16\) &", 1, S("group_size", "4", "30", "once", ("diff", "ci95"))),
        ("tab5_g16_u9", "Table 5 G=16 Δonce vs G=8, update 9", r"^\s*16 \(4\) &", 0, S("group_size", "16", "9", "once", ("diff", "ci95"))),
        ("tab5_g16_u30", "Table 5 G=16 Δonce vs G=8, update 30", r"^\s*16 \(4\) &", 1, S("group_size", "16", "30", "once", ("diff", "ci95"))),
        ("text_5.3_g16_u9", "§5.3 bullet: G=16 trails G=8 after 9 updates", r"After 9 updates it trails", 0,
         S("group_size", "16", "9", "once", ("diff", "ci95"))),
        ("text_5.3_g4_u30", "§5.3 bullet: G=4 above G=8 after 30 updates", r"After 30 updates \$G=4\$ is", 0,
         S("group_size", "4", "30", "once", ("diff", "ci95"))),
        ("tab6_pi05", "Table 6 RoboTwin π0.5 GRPO−PPO once (seed-paired)", r"RoboTwin \\pzf, 30 updates & once", 0,
         S("main", "30", "GRPO-PPO", "once", ("diff", "ci95"))),
        ("tab6_pi0", "Table 6 RoboTwin π0 GRPO−PPO once (seed-paired)", r"RoboTwin \\pz, 30 updates & once", 0,
         P("grpo_minus_ppo", "30", "success_once", ("mean", "ci95"))),
    ]


def get(summ, src):
    kind, keys = src
    if kind == "t072hb":
        lin = [x for x in summ["t072"]["lineages"] if x["task"] == "hb"][0]
        e = [x for x in lin["evals"] if x["step"] == 30][0]
        return e["d_once"], e["d_once_ci"]
    d = summ[kind]
    for k in keys[:-1]:
        d = d[k]
    a, b = keys[-1]
    return d[a], d[b]


def sig(ci):
    return ci[0] > 0 or ci[1] < 0


def r3(x):
    v = round(float(x) + 0.0, 3)
    return 0.0 if v == 0 else v


def fci(c):
    return f"[{r3(c[0]):+.3f}, {r3(c[1]):+.3f}]"


def parse_fig2(tex):
    """RoboTwin rows 3-5 of Figure 2: phi_eps at y-0.15, phi_xi at y+0.15 (CI = point -minus/+plus), interaction."""
    out = {}
    pat = re.compile(r"\((\d\.\d+),(\d\.\d+)\) \+= \((\d\.\d+),0\) -= \((\d\.\d+),0\)")
    for m in pat.finditer(tex):
        x, y, up, dn = map(float, m.groups())
        row, frac = int(round(y)), y - round(y)
        if row < 3:
            continue
        key = "phi_eps" if frac < 0 else "phi_xi"
        out[(row, key)] = dict(point=x, ci=[round(x - dn, 3), round(x + up, 3)],
                               string=m.group(0))
    for m in re.finditer(r"\\node\[font=\\footnotesize\] at \(axis cs:0\.197,(\d)\) \{\$(\\mathbf\{)?([+\-]\d\.\d{3})\}?\$\};", tex):
        row = int(m.group(1))
        if row >= 3:
            out[(row, "inter")] = dict(point=float(m.group(3)), bold=bool(m.group(2)), string=m.group(0))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t076")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. scene maps
    ab = scene_map_adjust_bottle()
    oft = scene_map_oft()
    dec = scene_map_decomp()
    (out / "scene_map_adjust_bottle.json").write_text(json.dumps(ab, indent=1))
    for t, v in oft.items():
        (out / f"scene_map_{t}.json").write_text(json.dumps(v, indent=1))
    (out / "scene_map_decomp16.json").write_text(json.dumps(dec, indent=1))
    print(f"adjust_bottle: 128 requested -> {ab['n_scenes']} scenes ({ab['n_moved']} moved, {ab['n_evals_scanned']} evals)")
    for t, v in oft.items():
        print(f"{t}: {v['n_reset_warnings']} reset warnings in {len(v['logs_scanned'])} logs -> {v['n_scenes']} scenes")
    print(f"decomp: {dec['n_states']} states -> {dec['n_scenes']} scenes, moved {dec['moved']}, overlap {dec['overlap_with_state_list']}")
    for t, v in oft.items():
        assert v["n_reset_warnings"] == 0, "OFT scene map is not the identity: extend the script"

    ab_map = {int(k): v for k, v in ab["map"].items()}
    seeds = sorted(ab_map)
    ident = Clusters(seeds, {s: s for s in seeds})
    scene = Clusters(seeds, ab_map)
    oft_ident = Clusters(seeds, {s: s for s in seeds})  # only n = 128 matters for the OFT identity map

    # 2. old scripts: orig / ident / scene
    tmp = Path(tempfile.mkdtemp(prefix="t076_", dir=os.environ.get("T076_TMP") or None))
    mods = fetch_old(tmp / "src")
    m70, m69, m71, m68, m72 = (mods[k] for k in ("t070_summary", "t069_summary", "t071_summary", "t068_summary", "t072_summary"))
    assert m71.t69 is m69 and m72.t68 is m68
    R = {}
    logs = {}
    for mode in ("orig", "ident", "scene"):
        R[mode] = {}
        cl = {"orig": None, "ident": ident, "scene": scene}[mode]
        CL["cur"] = cl
        r70 = make_t070(m70) if cl else {}
        r69 = make_t069(m69) if cl else {}
        with patched(m70, r70):
            R[mode]["t070"], logs[f"t070_{mode}"] = run_main(m70, ["--check"] if mode == "orig" else [], tmp / f"t070_{mode}")
        with patched(m69, r69):
            R[mode]["t071"], logs[f"t071_{mode}"] = run_main(m71, ["--check"] if mode == "orig" else [], tmp / f"t071_{mode}")
        CL["cur"] = oft_ident if cl else None   # OFT: identity map (no reseed) in both ident and scene
        r68 = make_t068(m68) if cl else {}
        with patched(m68, r68):
            R[mode]["t072"], logs[f"t072_{mode}"] = run_main(m72, [], tmp / f"t072_{mode}")
        print(f"[{mode}] done")
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("check")}  # noqa: E731  (--check only in orig)
    ident_check = {k: max_leaf_diff(strip(R["orig"][k]), strip(R["ident"][k])) for k in ("t070", "t071", "t072")}
    print("ident == orig, max |diff| per summary:", ident_check)
    assert all(v < 1e-9 for v in ident_check.values()), ident_check

    # 3. figure 2
    dci = decomp_ci({int(k): v for k, v in dec["map"].items()})
    lit = {label: decomp_literal_check(p) for label, p, _ in DECOMP}

    # 4. compare with main.tex
    tex = MAIN_TEX.read_text()
    lines = tex.splitlines()
    rows = []
    for iid, label, pat, nth, src in tex_items():
        hit = [(i + 1, ln) for i, ln in enumerate(lines) if re.search(pat, ln) and CI_RE.search(ln)]  # CI lines only
        assert len(hit) == 1, (iid, pat, [h[0] for h in hit])
        lno, ln = hit[0]
        cis = CI_RE.findall(ln)
        d_s, lo_s, hi_s = cis[nth]
        rep_ci = [fnum(lo_s), fnum(hi_s)]
        mt = list(CI_RE.finditer(ln))[nth]
        d0, ci0 = get(R["orig"], src)
        d1, ci1 = get(R["scene"], src)
        assert abs(d0 - d1) < 1e-9, (iid, d0, d1)   # point estimate unchanged
        rep_d = fnum(d_s)
        repro_ok = (abs(abs(r3(d0)) - abs(rep_d)) < 1e-9 and r3(ci0[0]) == r3(rep_ci[0]) and r3(ci0[1]) == r3(rep_ci[1]))
        rows.append(dict(
            id=iid, item=label, tex_line=lno, report_string=mt.group(0), report_diff=rep_d, report_ci=rep_ci,
            repro_diff=round(float(d0), 4), repro_ci=[round(float(x), 4) for x in ci0], repro_matches_report=repro_ok,
            scene_ci=[round(float(x), 4) for x in ci1],
            width_ratio=round((ci1[1] - ci1[0]) / (ci0[1] - ci0[0]), 3) if ci0[1] > ci0[0] else None,
            sig_report=sig(rep_ci), sig_repro=sig(ci0), sig_scene=sig(ci1), sig_changed=sig(ci0) != sig(ci1),
            n_clusters=128 if iid.startswith("tab2_oft") else scene.K))
    fig = parse_fig2(tex)
    for row, label in ((3, DECOMP[0][0]), (4, DECOMP[1][0]), (5, DECOMP[2][0])):
        for key, nm in (("phi_eps", "φε"), ("phi_xi", "φξ"), ("inter", "interaction")):
            f = fig[(row, key)]
            o, s = dci[label]["orig"][key], dci[label]["scene"][key]
            if key == "inter":
                rep_ci, rep_sig = None, f["bold"]
                repro_ok = r3(o["point"]) == f["point"]
            else:
                rep_ci, rep_sig = f["ci"], sig(f["ci"])
                repro_ok = (r3(o["point"]) == f["point"] and abs(r3(o["ci95"][0]) - rep_ci[0]) <= 0.0011
                            and abs(r3(o["ci95"][1]) - rep_ci[1]) <= 0.0011)  # bars = rounded point -/+ rounded widths
            assert np.allclose(o["ci95"], lit[label][key], atol=1e-12), (label, key, o["ci95"], lit[label][key])
            rows.append(dict(
                id=f"fig2_r{row}_{key}", item=f"Figure 2 {label}: {nm}", tex_line=next(i + 1 for i, ln in enumerate(lines) if f["string"] in ln),
                report_string=f["string"], report_diff=f["point"], report_ci=rep_ci,
                repro_diff=round(o["point"], 4), repro_ci=[round(x, 4) for x in o["ci95"]], repro_matches_report=repro_ok,
                scene_ci=[round(x, 4) for x in s["ci95"]],
                width_ratio=round((s["ci95"][1] - s["ci95"][0]) / (o["ci95"][1] - o["ci95"][0]), 3),
                sig_report=rep_sig, sig_repro=sig(o["ci95"]), sig_scene=sig(s["ci95"]),
                sig_changed=sig(o["ci95"]) != sig(s["ci95"]), n_clusters=dci[label]["scene"]["n_clusters"],
                decomp_py_literal_ci=[round(x, 4) for x in lit[label][key]]))

    # 5. outputs
    cols = ["id", "item", "tex_line", "report_string", "report_diff", "report_ci", "repro_diff", "repro_ci",
            "repro_matches_report", "scene_ci", "width_ratio", "sig_report", "sig_repro", "sig_scene", "sig_changed",
            "n_clusters"]
    with open(out / "ci_compare.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([json.dumps(r[c], ensure_ascii=False) if isinstance(r[c], list) else r[c] for c in cols])
    write_md(rows, ab, oft, dec, ident_check, out / "ci_compare.md")
    json.dump(dict(task="T076", method=__doc__.strip(), old_scripts=OLD, ident_equals_orig_max_abs_diff=ident_check,
                   rows=rows, decomp=dci, decomp_py_literal=lit,
                   summaries={m: R[m] for m in R}), open(out / "t076_results.json", "w"), indent=1, ensure_ascii=False)
    for r in rows:
        print(f"{r['id']:18s} rep {r['report_string'][:40]:40s} repro {fci(r['repro_ci'])} ok={r['repro_matches_report']} "
              f"scene {fci(r['scene_ci'])} x{r['width_ratio']} sig {r['sig_repro']}->{r['sig_scene']}")
    print("wrote", out)


def write_md(rows, ab, oft, dec, ident_check, path):
    yn = lambda b: "유의" if b else "–"  # noqa: E731
    L = ["# T076 RoboTwin CI: episode 단위 vs 장면 단위 cluster bootstrap", "",
         f"- adjust_bottle held-out 128 seed → 장면 {ab['n_scenes']}개 (옮겨진 seed {ab['n_moved']}개, eval {ab['n_evals_scanned']}회 확인). "
         f"OFT 두 과제: 재추첨 경고 0건 → 장면 128개 (CI 변화 없음). Figure 2의 16 상태: 장면 {dec['n_scenes']}개, 겹침 {len(dec['overlap_with_state_list'])}개.",
         "- 기존 방식 재현 = 원래 스크립트(고정 commit)를 그대로 실행한 값. 장면 단위 = 같은 장면 episode를 함께 resample "
         "(그 밖의 방식·rng·횟수 동일). 점추정은 두 방식에서 같다(assert).",
         f"- 자체 검증: 장면 함수를 장면 1개 = episode 1개로 돌리면 원래 스크립트 결과와 같다 (요약 json 최대 차이 "
         f"{', '.join(f'{k} {v:.0e}' for k, v in ident_check.items())}).",
         "- 유의 = 95% CI가 0을 포함하지 않음. 폭 비 = 장면 단위 CI 폭 / 기존 CI 폭.", "",
         "| 항목 | main.tex 행 | 보고서 현재 문자열 | 기존 방식 재현 (Δ, CI) | 재현=보고서 | 장면 단위 CI | 폭 비 | 유의 (기존→장면) | 유의성 변화 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rs = r["report_string"].replace("|", "\\|")
        L.append(f"| {r['item']} | {r['tex_line']} | `{rs}` | {r['repro_diff']:+.3f} {fci(r['repro_ci'])} | "
                 f"{'예' if r['repro_matches_report'] else '**아니오**'} | {fci(r['scene_ci'])} | {r['width_ratio']} | "
                 f"{yn(r['sig_repro'])} → {yn(r['sig_scene'])} | {'**바뀜**' if r['sig_changed'] else '없음'} |")
    ch = [r for r in rows if r["sig_changed"]]
    L += ["", f"유의성이 바뀐 항목: {len(ch)}개" + (": " + ", ".join(r["item"] for r in ch) if ch else "")]
    bad = [r for r in rows if not r["repro_matches_report"]]
    if bad:
        L += ["", "재현값이 보고서 문자열과 다른 항목: " + ", ".join(f"{r['item']} (보고서 `{r['report_string']}`, 재현 "
                                                       f"{r['repro_diff']:+.4f} {r['repro_ci']})" for r in bad)]
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
