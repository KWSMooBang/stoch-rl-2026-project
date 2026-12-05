"""T064: when / where / how much the trained residual corrects (RoboTwin adjust_bottle pi0.5 + ManiSkill E2).

Inputs (CPU only):
  - existing eval_episodes.jsonl of the T059/T060 RoboTwin runs and T022/T030 ManiSkill runs (episode outcomes,
    episode-mean res_abs / clip): rescue / harm counts on the full 128 held-out set
  - decision logs of the T064 re-evaluations (vla_residual/t064_eval.sh, VR_DEC_LOG=1):
    /outputs/StochRL/t064/eval/<tag>/declog/*.npz
Quantities per decision t, residual dim d:  s = tanh(u) in [-1, 1] (fraction of the bound alpha),
  physical correction alpha*s, executed correction a - a_base (after the env's action / joint-limit clip),
  saturation |s| > 0.9 (residual at the alpha bound), limit clip (a != a_base + alpha*s).
Phases: privileged sim state (RoboTwin: bottle functional point + active gripper per ~10 physics steps;
  ManiSkill: carrot / plate / TCP / is_grasping at decision boundaries).
Writes figures (PNG 2x + PDF) and t064_stats.json to /outputs/StochRL/t064.
usage: python vla_residual/t064_analysis.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib
import matplotlib.font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("/outputs/StochRL/t064")
EV = OUT / "eval"
RUNS = Path("/outputs/StochRL/runs")
# Okabe-Ito (colorblind-safe), fixed per algorithm
COL = {"GRPO": "#0072B2", "PPO": "#D55E00", "base": "#7F7F7F"}
RT_TAGS = {"rt-base": ("base", None), "rt-g0": ("GRPO", 0), "rt-g1": ("GRPO", 1), "rt-g2": ("GRPO", 2),
           "rt-p0": ("PPO", 0)}
MS_TAGS = {"ms-b0": ("base", None), "ms-g0": ("GRPO", 0), "ms-g1": ("GRPO", 1), "ms-g2": ("GRPO", 2)}
RT_BASE_TAG, MS_BASE_TAG = "rt-base", "ms-b0"
RT_DIMS = ["j1", "j2", "j3", "j4", "j5", "j6", "grip"]
MS_DIMS = ["x", "y", "z", "roll", "pitch", "yaw", "grip"]
PHASES = ["approach", "grasp", "carry", "place"]
PH_KO = {"approach": "접근", "grasp": "잡기", "carry": "운반", "place": "놓기"}
SAT = 0.9
for _f in ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"):
    if os.path.exists(_f):
        matplotlib.font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False, "pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.5, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")  # 2x of 100 dpi
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def jl(p):
    return [json.loads(l) for l in open(p)]


# ------------------------------------------------------------------ episode-level (existing logs, 128 held-out)
def episode_level():
    st = {}
    base = {x["seed"]: x for x in jl("/outputs/StochRL/t059/base/eval_episodes.jsonl")}
    rt_runs = {"GRPO s0": "t059-adjust_bottle-grpo-s0", "GRPO s1": "t060-grpo-s1", "GRPO s2": "t060-grpo-s2",
               "PPO s0": "t059-adjust_bottle-ppo-s0"}
    st["robotwin"] = {}
    for name, r in rt_runs.items():
        d = {x["seed"]: x for x in jl(RUNS / r / "eval_episodes.jsonl") if x["resume_step"] == 18}  # step-27 eval
        row = {}
        for m in ("success_once", "success_at_end"):
            b = np.array([base[s][m] for s in d]); p = np.array([d[s][m] for s in d])
            row[m] = dict(base=float(b.mean()), policy=float(p.mean()), rescue=int((~b & p).sum()),
                          harm=int((b & ~p).sum()), n=len(d))
        ra = np.array([d[s]["res_abs"] for s in d]); cl = np.array([d[s]["clip"] for s in d])
        su = np.array([d[s]["success_at_end"] for s in d])
        row.update(res_abs_succ=float(ra[su].mean()), res_abs_fail=float(ra[~su].mean()),
                   clip_succ=float(cl[su].mean()), clip_fail=float(cl[~su].mean()), res_abs=float(ra.mean()),
                   clip=float(cl.mean()))
        st["robotwin"][name] = row
    b0 = {x["eid"]: x for x in jl("/outputs/StochRL/t050/b0/rep0/eval_episodes.jsonl")}
    b1 = {x["eid"]: x for x in jl("/outputs/StochRL/t050/b0/rep1/eval_episodes.jsonl")}
    ms_runs = {"GRPO s0": "t022-grpo-s0", "GRPO s1": "t030-grpo-s1", "GRPO s2": "t030-grpo-s2"}
    st["maniskill"] = {}
    for name, r in list(ms_runs.items()) + [("B0 rep1 (noise-only ref)", None)]:
        d = b1 if r is None else {x["eid"]: x for x in jl(RUNS / r / "eval_episodes.jsonl") if x["eval"] == 2}
        row = {}
        for m in ("success_once", "success_at_end"):
            b = np.array([b0[s][m] for s in d]); p = np.array([d[s][m] for s in d])
            row[m] = dict(base=float(b.mean()), policy=float(p.mean()), rescue=int((~b & p).sum()),
                          harm=int((b & ~p).sum()), n=len(d))
        st["maniskill"][name] = row
    return st


# ------------------------------------------------------------------ RoboTwin decision logs
def rt_gripper_open_thr(g):
    return 0.5 * (np.nanmax(g) + np.nanmin(g)) if np.isfinite(g).any() else 0.5


def load_rt(tag):
    eps = []
    for f in sorted(glob.glob(str(EV / tag / "declog" / "s*.npz"))):
        z = np.load(f, allow_pickle=False)
        act = int(z["qpose_tag"])  # 1 -> right arm grasps, 0 -> left
        perm = list(range(7, 14)) + list(range(7)) if act == 1 else list(range(14))  # [active 7 | idle 7]
        u = z["u"][:, :14]
        s = np.tanh(u)[:, perm]
        alpha = z["alpha"][perm]
        a, ab = z["a"][:, :, perm], z["a_base"][:, :, perm]
        raw = ab + (alpha * s)[:, None]
        e = dict(seed=int(z["seed"]), act=act, s=s, phys=alpha * s, alpha=alpha,
                 exec=np.abs(a - ab).mean(1), clip=(np.abs(raw - a) > 1e-6).mean(1),
                 base_range=np.abs(ab[:, -1] - ab[:, 0]), base=ab, aexec=a,
                 s_any=z["s_any"].astype(bool), s_end=z["s_end"].astype(bool), frames=z["frames"],
                 start=z["start"], trace=z["trace"])
        e["succ_once"] = bool(e["s_any"].any())
        e["succ_end"] = bool(e["s_end"][-1])
        eps.append(e)
    return eps


def rt_phase_weights(e):
    """[T, 4] fraction of logged physics steps of each decision in approach / grasp / carry / place."""
    tr = e["trace"]  # [T, L, 6]: fx fy fz lgrip rgrip ok
    z0 = float(e["start"][0][2])
    g = tr[:, :, 4] if e["act"] == 1 else tr[:, :, 3]
    lifted = tr[:, :, 2] > z0 + 0.02
    ok = tr[:, :, 5] > 0.5
    valid = np.isfinite(tr[:, :, 2])
    closed = g < RT_GRIP_THR
    ph = np.full(tr.shape[:2], -1)
    ph[valid & ~lifted & ~closed & ~ok] = 0
    ph[valid & ~lifted & closed & ~ok] = 1
    ph[valid & lifted & ~ok] = 2
    ph[valid & ok] = 3
    w = np.stack([(ph == k).sum(1) for k in range(4)], 1).astype(float)
    return w / np.maximum(w.sum(1, keepdims=True), 1)


RT_GRIP_THR = 0.5


# ------------------------------------------------------------------ ManiSkill decision logs
def load_ms(tag):
    eps = []
    for f in sorted(glob.glob(str(EV / tag / "declog" / "e*_b*.npz"))):
        z = np.load(f, allow_pickle=False)
        B = z["u"].shape[0]
        for i in range(B):
            u = z["u"][i, :, :7]
            s = np.tanh(u)
            alpha = z["alpha"]
            a, ab = z["a"][i], z["a_base"][i]  # [T, K, 7]
            raw = ab + (alpha * s)[:, None]
            ps = {k[3:]: z[k][i] for k in z.files if k.startswith("ps_")}  # [T+1, ...]
            e = dict(eid=int(z["eids"][i]), s=s, phys=alpha * s, alpha=alpha, exec=np.abs(a - ab).mean(1),
                     clip=(np.abs(raw - a) > 1e-6).mean(1), base_mag=np.abs(ab).mean(1), base=ab, aexec=a,
                     s_any=z["s_any"][i].astype(bool), s_end=z["s_end"][i].astype(bool), ps=ps,
                     frames=z["frames"][i] if "frames" in z.files else None)
            e["succ_once"] = bool(e["s_any"].any())
            e["succ_end"] = bool(e["s_end"][-1])
            eps.append(e)
    return eps


MS_NEAR = 0.05  # m, TCP-carrot distance below which a not-yet-grasped state counts as "grasp"


def ms_phase(e):
    """[T] phase index of each decision's start state."""
    ps = e["ps"]
    T = e["s"].shape[0]
    g = ps["grasp"][:T] > 0.5
    once = ps["once"][:T] > 0.5
    xy = ps["xy_ok"][:T] > 0.5
    near = ps["d_tcp"][:T] < MS_NEAR
    ph = np.where(~g & ~near, 0, np.where(~g & near, 1, np.where(g & ~xy, 2, 3)))
    ph = np.where(once, 3, ph)
    return ph


# ------------------------------------------------------------------ aggregation helpers
def mag(e, key="s"):
    return np.abs(e[key])  # [T, D]


def groups(eps_by_tag, tags):
    out = {}
    for t in tags:
        if t in eps_by_tag:
            out.setdefault(tags[t][0], []).append((t, eps_by_tag[t]))
    return out


def seed_mean(per_seed):
    a = np.array(per_seed, dtype=float)
    return np.nanmean(a, 0), (np.nanmin(a, 0), np.nanmax(a, 0))


def main():
    stats = dict(episode_level=episode_level())
    rt = {t: load_rt(t) for t in list(RT_TAGS) if (EV / t / "declog").exists()}
    ms = {t: load_ms(t) for t in list(MS_TAGS) if (EV / t / "declog").exists()}
    rt_tags = RT_TAGS
    stats["n_logged"] = {t: len(v) for t, v in {**rt, **ms}.items()}
    stats["robotwin"] = analyze(rt, rt_tags, "rt")
    stats["maniskill"] = analyze(ms, MS_TAGS, "ms")
    plot_bound(stats, rt_tags)
    for k in ("robotwin", "maniskill"):
        stats[k].pop("_absS", None)
    cases = rescue_harm(rt, RT_BASE_TAG, ["rt-g0", "rt-g1", "rt-g2", "rt-p0"], "rt", "seed")
    cases_ms = rescue_harm(ms, MS_BASE_TAG, ["ms-g0", "ms-g1", "ms-g2"], "ms", "eid")
    stats["cases"] = dict(robotwin=cases, maniskill=cases_ms)
    stats["fail_modes"] = dict(robotwin=fail_modes(rt, RT_BASE_TAG, ["rt-g0", "rt-g1", "rt-g2", "rt-p0"], "rt", "seed"),
                               maniskill=fail_modes(ms, MS_BASE_TAG, ["ms-g0", "ms-g1", "ms-g2"], "ms", "eid"))
    json.dump(stats, open(OUT / "t064_stats.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in stats.items() if k != "episode_level"}, indent=1, default=float)[:6000])


def analyze(eps_by_tag, tags, env):
    """Per-decision curves, per-dim bars, phases, saturation / clip. Returns stats dict, writes figures."""
    pol = {t: v for t, v in eps_by_tag.items() if tags.get(t, ("base",))[0] != "base"}
    if not pol:
        return {}
    dims = RT_DIMS if env == "rt" else MS_DIMS
    st = {}
    T = next(iter(pol.values()))[0]["s"].shape[0]
    D = 14 if env == "rt" else 7
    # ---- (i) decision-step curve: mean_d |s| by decision, success vs failure (success_at_end), per run
    curves = {}
    for t, eps in pol.items():
        algo, sd = tags[t]
        for lab, sel in (("success", True), ("failure", False)):
            m = [mag(e)[:, :7 if env == "rt" else 7].mean(1) for e in eps if e["succ_end"] == sel]
            curves.setdefault((algo, lab), []).append(np.mean(m, 0) if m else np.full(T, np.nan))
        st.setdefault("runs", {})[t] = dict(
            algo=algo, seed=sd, n=len(eps), succ_once=float(np.mean([e["succ_once"] for e in eps])),
            succ_end=float(np.mean([e["succ_end"] for e in eps])),
            s_abs=float(np.mean([mag(e).mean() for e in eps])),
            s_abs_by_dec=np.mean([mag(e).mean(1) for e in eps], 0).tolist(),
            s_abs_by_dim=np.mean([mag(e).mean(0) for e in eps], 0).tolist(),
            phys_by_dim=np.mean([mag(e, "phys").mean(0) for e in eps], 0).tolist(),
            exec_by_dim=np.mean([e["exec"].mean(0) for e in eps], 0).tolist(),
            sat_frac=float(np.mean([(mag(e) > SAT).mean() for e in eps])),
            sat_frac_by_dim=np.mean([(mag(e) > SAT).mean(0) for e in eps], 0).tolist(),
            s_gt05_frac=float(np.mean([(mag(e) > 0.5).mean() for e in eps])),
            limit_clip_frac=float(np.mean([e["clip"].mean() for e in eps])),
            limit_clip_by_dim=np.mean([e["clip"].mean(0) for e in eps], 0).tolist(),
            sign_by_dim=np.mean([e["s"].mean(0) for e in eps], 0).tolist(),
            # share of E[s^2] explained by a constant per-dim offset (1 = state-independent bias, 0 = zero-mean)
            offset_share_by_dim=(np.concatenate([e["s"] for e in eps]).mean(0) ** 2
                                 / np.maximum((np.concatenate([e["s"] for e in eps]) ** 2).mean(0), 1e-12)).tolist(),
            offset_share_by_dec=[float((np.stack([e["s"][t] for e in eps]).mean(0) ** 2).sum()
                                       / max((np.stack([e["s"][t] for e in eps]) ** 2).mean(0).sum(), 1e-12))
                                 for t in range(T)],
            s_abs_q=np.quantile(np.concatenate([np.abs(e["s"]).ravel() for e in eps]), [0.5, 0.9, 0.99, 1.0]).tolist(),
            s_abs_succ=float(np.mean([mag(e).mean() for e in eps if e["succ_end"]] or [np.nan])),
            s_abs_fail=float(np.mean([mag(e).mean() for e in eps if not e["succ_end"]] or [np.nan])))
        if env == "rt":
            st["runs"][t]["rel_to_base_range_by_dim"] = np.mean(
                [np.abs(e["phys"]).mean(0) / np.maximum(e["base_range"].mean(0), 1e-3) for e in eps], 0).tolist()
        else:
            st["runs"][t]["rel_to_base_by_dim"] = np.mean(
                [np.abs(e["phys"]).mean(0) / np.maximum(e["base_mag"].mean(0), 1e-4) for e in eps], 0).tolist()
    # ---- phases
    ph_stats = {}
    for t, eps in pol.items():
        acc = np.zeros(4); wsum = np.zeros(4); accd = np.zeros((4, D)); occ = np.zeros(4)
        for e in eps:
            if env == "rt":
                w = rt_phase_weights(e)  # [T,4]
            else:
                ph = ms_phase(e)
                w = np.eye(4)[ph]
            m = mag(e)
            acc += (w * m.mean(1, keepdims=True)).sum(0)
            accd += w.T @ m
            wsum += w.sum(0)
        ph_stats[t] = dict(s_abs=(acc / np.maximum(wsum, 1e-9)).tolist(), weight=(wsum / wsum.sum()).tolist(),
                           s_abs_by_dim=(accd / np.maximum(wsum[:, None], 1e-9)).tolist())
    st["phases"] = ph_stats
    # base phase occupancy (where does the base spend its time)
    for t, eps in eps_by_tag.items():
        if tags.get(t, ("x",))[0] == "base":
            w = np.zeros(4)
            for e in eps:
                w += (rt_phase_weights(e) if env == "rt" else np.eye(4)[ms_phase(e)]).sum(0)
            st["base_phase_weight"] = (w / w.sum()).tolist()
    st["_absS"] = {t: np.concatenate([np.abs(e["s"]).ravel() for e in eps]) for t, eps in pol.items()}
    plot_curves(curves, T, env, st)
    plot_dims(st, env, dims, pol, tags)
    plot_phases(st, env, pol, tags)
    return st


def plot_bound(stats, rt_tags):
    """(v) boundedness: CDF of |tanh mu| over all decisions x dims, per run; alpha bound at 1, saturation at SAT."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.28))
    for ax, key, tags, ttl in ((axes[0], "robotwin", rt_tags, "RoboTwin adjust_bottle"),
                               (axes[1], "maniskill", MS_TAGS, "ManiSkill PutOnPlate E2")):
        S = stats[key].get("_absS", {})
        done = set()
        for t, v in S.items():
            algo = tags[t][0]
            x = np.sort(v); y = np.arange(1, len(x) + 1) / len(x)
            ax.plot(x, y, color=COL[algo], lw=1.4, label=algo if algo not in done else None)
            done.add(algo)
        ax.axvline(SAT, color="#333333", lw=0.6, ls=":")
        ax.text(SAT, 0.55, f" 포화\n {SAT}", fontsize=6.5, color="#333333")
        if S:
            mx = max(float(v.max()) for v in S.values())
            sf = 100 * float(np.mean(np.concatenate(list(S.values())) > SAT))
            ax.text(0.98, 0.3, f"최대 |tanh μ| = {mx:.2f}\n|tanh μ|>{SAT}: {sf:.1f}%", ha="right", fontsize=6.5,
                    transform=ax.transAxes, color="#333333")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("|tanh μ| (1 = α 경계)")
        ax.set_ylabel("누적 비율 (결정 × 차원)")
        ax.set_title(ttl)
        ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(0.86, 0.12))
    save(fig, "fig_v_bound_cdf")


def plot_curves(curves, T, env, st):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(1, T + 1)
    for (algo, lab), arrs in sorted(curves.items(), key=lambda kv: (kv[0][0], kv[0][1] != "success")):
        mu, (lo, hi) = seed_mean(arrs)
        ls = "-" if lab == "success" else "--"
        ax.plot(x, mu, ls, color=COL[algo], lw=1.6, marker="o" if T <= 4 else None, ms=4,
                label=f"{algo} ({'성공' if lab == 'success' else '실패'} ep)")
        if len(arrs) > 1:
            ax.fill_between(x, lo, hi, color=COL[algo], alpha=0.12 if lab == "success" else 0.06, lw=0)
    ax.set_xlabel("결정 단계 t")
    lab = "active arm" if env == "rt" else ""
    ax.set_ylabel(f"|tanh μ| ({'활성 팔 7차원' if env == 'rt' else '7차원'} 평균, α 대비)")
    ax.set_xticks(x if T <= 4 else x[::3])
    ax.set_ylim(bottom=0)
    ax.set_title("RoboTwin adjust_bottle (π0.5)" if env == "rt" else "ManiSkill PutOnPlate E2 (π0.5)")
    ax.legend(fontsize=6.5)
    save(fig, f"fig_i_decision_curve_{env}")


def plot_dims(st, env, dims, pol, tags):
    runs = st["runs"]
    algos = [a for a in ("GRPO", "PPO") if any(r["algo"] == a for r in runs.values())]
    if env == "rt":
        labels = [f"활성 {d}" for d in dims] + ["유휴 팔 j", "유휴 grip"]

        def red(v):
            v = np.asarray(v)
            return np.concatenate([v[:7], [v[7:13].mean(), v[13]]])
    else:
        labels = dims

        def red(v):
            return np.asarray(v)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.3))
    w = 0.8 / len(algos)
    for k, (key, ttl) in enumerate((("s_abs_by_dim", "평균 |tanh μ| (α 대비)"), ("sign_by_dim", "평균 tanh μ (부호 있음, α 대비)"))):
        ax = axes[k]
        for j, a in enumerate(algos):
            vals = np.array([red(r[key]) for r in runs.values() if r["algo"] == a])
            mu = vals.mean(0)
            xs = np.arange(len(labels)) + (j - (len(algos) - 1) / 2) * w
            ax.bar(xs, mu, w * 0.92, color=COL[a], label=f"{a} (n seed={len(vals)})")
            if len(vals) > 1:
                ax.errorbar(xs, mu, yerr=[mu - vals.min(0), vals.max(0) - mu], fmt="none", ecolor="#333333",
                            elinewidth=0.6, capsize=1.5)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel(ttl)
        if k == 1:
            ax.axhline(0, color="#333333", lw=0.6)
        ax.legend(fontsize=6.5)
    fig.suptitle("RoboTwin: 차원별 수정 (활성 팔 = 병을 잡는 팔)" if env == "rt" else "ManiSkill: 차원별 수정 (EE Δ위치·Δ회전·그리퍼)",
                 fontsize=8.5)
    save(fig, f"fig_ii_dims_{env}")


def plot_phases(st, env, pol, tags):
    ph = st["phases"]
    algos = [a for a in ("GRPO", "PPO") if any(tags[t][0] == a for t in ph)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.8 / len(algos)
    for j, a in enumerate(algos):
        vals = np.array([ph[t]["s_abs"] for t in ph if tags[t][0] == a])
        mu = vals.mean(0)
        xs = np.arange(4) + (j - (len(algos) - 1) / 2) * w
        ax.bar(xs, mu, w * 0.92, color=COL[a], label=a)
        if len(vals) > 1:
            ax.errorbar(xs, mu, yerr=[mu - vals.min(0), vals.max(0) - mu], fmt="none", ecolor="#333333",
                        elinewidth=0.6, capsize=1.5)
    occ = st.get("base_phase_weight")
    ax.set_xticks(np.arange(4))
    pw = np.mean([ph[t]["weight"] for t in ph], 0)
    ax.set_xticklabels([f"{PH_KO[p]}\n(시간 {pw[i]*100:.0f}%)" for i, p in enumerate(PHASES)])
    ax.set_ylabel("|tanh μ| 평균 (α 대비)")
    ax.set_title("RoboTwin: 접촉 단계별 수정" if env == "rt" else "ManiSkill: 접촉 단계별 수정")
    ax.legend(fontsize=6.5)
    save(fig, f"fig_iv_phases_{env}")


# ------------------------------------------------------------------ rescue / harm
def rescue_harm(eps_by_tag, base_tag, pol_tags, env, key):
    if base_tag not in eps_by_tag:
        return {}
    base = {e[key]: e for e in eps_by_tag[base_tag]}
    out = {}
    for t in pol_tags:
        if t not in eps_by_tag:
            continue
        res, harm = [], []
        for e in eps_by_tag[t]:
            b = base.get(e[key])
            if b is None:
                continue
            if not b["succ_end"] and e["succ_end"]:
                res.append(e[key])
            if b["succ_end"] and not e["succ_end"]:
                harm.append(e[key])
        n = sum(1 for e in eps_by_tag[t] if e[key] in base)
        mr = [float(mag(e).mean()) for e in eps_by_tag[t] if e[key] in res]
        mh = [float(mag(e).mean()) for e in eps_by_tag[t] if e[key] in harm]
        mk = [float(mag(e).mean()) for e in eps_by_tag[t] if e[key] in base and e[key] not in res + harm]
        out[t] = dict(n=n, rescue=res, harm=harm, s_abs_rescue=float(np.mean(mr)) if mr else None,
                      s_abs_harm=float(np.mean(mh)) if mh else None, s_abs_same=float(np.mean(mk)) if mk else None)
    plot_cases(eps_by_tag, base, out, pol_tags, env, key)
    return out


def plot_state_trace(fig, gs, col, e, b, env, tag):
    """Privileged state over the episode, base (grey) vs residual (algorithm colour)."""
    algo = "PPO" if tag.endswith("p0") else "GRPO"
    ax0 = fig.add_subplot(gs[0, col]); ax1 = fig.add_subplot(gs[1, col], sharex=ax0)
    for ep, c, nm in ((b, COL["base"], "base"), (e, COL[algo], tag)):
        if env == "rt":
            tr = ep["trace"]  # [T, L, 6]
            T, L = tr.shape[:2]
            x = (np.arange(T)[:, None] + np.linspace(0, 1, L)[None]).ravel()
            ok = np.isfinite(tr[:, :, 2]).ravel()
            g = (tr[:, :, 4] if ep["act"] == 1 else tr[:, :, 3]).ravel()
            ax0.plot(x[ok], tr[:, :, 2].ravel()[ok], color=c, lw=1.2, label=nm)
            ax1.plot(x[ok], g[ok], color=c, lw=1.2)
        else:
            x = np.arange(ep["ps"]["d_tcp"].shape[0])
            ax0.plot(x, ep["ps"]["d_tcp"], color=c, lw=1.2, label=nm)
            ax1.plot(x, ep["ps"]["d_xy"], color=c, lw=1.2)
    if env == "rt":
        ax0.axhline(0.9, color="#333333", lw=0.5, ls=":")
        ax0.set_ylabel("병 높이 z (m)", fontsize=6.5); ax1.set_ylabel("활성 그리퍼 (1=열림)", fontsize=6.5)
        ax1.set_xlabel("결정 t (물리 스텝 비례)", fontsize=6.5)
    else:
        ax0.set_ylabel("TCP–당근 (m)", fontsize=6.5); ax1.set_ylabel("당근–접시 xy (m)", fontsize=6.5)
        ax1.set_xlabel("결정 경계 t", fontsize=6.5)
    for ax in (ax0, ax1):
        ax.yaxis.tick_right(); ax.yaxis.set_label_position("right"); ax.tick_params(labelsize=6)
    plt.setp(ax0.get_xticklabels(), visible=False)
    ax0.legend(fontsize=6, loc="best")


def fail_mode(e, env):
    """Coarse outcome category of one episode from privileged state."""
    if env == "rt":
        tr = e["trace"]
        z0 = float(e["start"][0][2])
        lifted = bool(np.nanmax(tr[:, :, 2]) > z0 + 0.02)
        if e["succ_end"]:
            return "success"
        if e["succ_once"]:
            return "success_lost"
        return "lifted_not_placed" if lifted else "never_lifted"
    ps = e["ps"]
    if e["succ_end"]:
        return "success"
    if e["succ_once"]:
        return "success_lost"
    return "grasped_not_placed" if (ps["grasp"] > 0.5).any() else "never_grasped"


def fail_modes(eps_by_tag, base_tag, pol_tags, env, key):
    """Base outcome categories, and for each policy which base categories it rescues / where its harms end up."""
    if base_tag not in eps_by_tag:
        return {}
    base = {e[key]: e for e in eps_by_tag[base_tag]}
    from collections import Counter

    out = dict(base=dict(Counter(fail_mode(e, env) for e in base.values())))
    for t in pol_tags:
        if t not in eps_by_tag:
            continue
        pe = {e[key]: e for e in eps_by_tag[t]}
        c = Counter()
        for k, b in base.items():
            if k in pe:
                c[(fail_mode(b, env), fail_mode(pe[k], env))] += 1
        out[t] = {f"{a}->{b}": n for (a, b), n in sorted(c.items())}
    return out


def plot_cases(eps_by_tag, base, out, pol_tags, env, key):
    """Panel: for one rescue and one harm example (first GRPO run that has one), base vs residual frames at decision
    boundaries + per-dim |tanh mu| heatmap."""
    picks = []
    for kind in ("rescue", "harm"):
        for t in pol_tags:
            if t in out and out[t][kind]:
                eps = {e[key]: e for e in eps_by_tag[t]}
                # largest-correction example among this run's cases (most visible)
                cid = max(out[t][kind], key=lambda c: mag(eps[c]).mean())
                picks.append((kind, t, cid, eps[cid]))
                break
    if not picks:
        return
    dims = (["활성 " + d for d in RT_DIMS] + ["유휴 " + d for d in RT_DIMS]) if env == "rt" else MS_DIMS
    for kind, t, cid, e in picks:
        b = base[cid]
        fr_p, fr_b = e["frames"], b["frames"]
        if fr_p is None or fr_b is None:
            continue
        T = e["s"].shape[0]
        idx = list(range(T + 1)) if env == "rt" else [0, 3, 6, 9, 12, 16]
        n = len(idx)
        fig = plt.figure(figsize=(1.25 * n + 4.6, 2.5))
        gs = fig.add_gridspec(2, n + 3, width_ratios=[1] * n + [1.5, 0.35, 1.6], hspace=0.12, wspace=0.05)
        plot_state_trace(fig, gs, n + 2, e, b, env, t)
        for r, (fr, ep, nm) in enumerate(((fr_b, b, "base"), (fr_p, e, t))):
            for c, k in enumerate(idx):
                ax = fig.add_subplot(gs[r, c])
                ax.imshow(fr[min(k, len(fr) - 1)])
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(f"t={k}", fontsize=7)
                if c == 0:
                    ax.set_ylabel(f"{nm}\n{'성공' if ep['succ_end'] else '실패'}", fontsize=7)
        ax = fig.add_subplot(gs[:, n])
        im = ax.imshow(np.abs(e["s"]).T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(dims)))
        ax.set_yticklabels(dims, fontsize=5.5)
        ax.set_xticks(range(T))
        ax.set_xticklabels([str(i + 1) for i in range(T)] if T <= 4 else [str(i + 1) if i % 3 == 0 else "" for i in range(T)],
                           fontsize=6)
        ax.set_xlabel("결정 t", fontsize=7)
        ax.grid(False)
        ax.yaxis.tick_right()
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, location="top")
        cb.set_label("|tanh μ|", fontsize=6.5); cb.ax.tick_params(labelsize=6)
        ttl = "구제 (base 실패 → residual 성공)" if kind == "rescue" else "손상 (base 성공 → residual 실패)"
        fig.suptitle(f"{'RoboTwin' if env == 'rt' else 'ManiSkill'} {ttl}: {t}, {key} {cid}", fontsize=8, y=1.1)
        save(fig, f"fig_iii_{kind}_{env}")


if __name__ == "__main__":
    main()
