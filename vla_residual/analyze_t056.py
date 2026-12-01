"""T056 stage-1 analysis (CPU): AR(1) exploration-noise sweep at mu = 0 (24 train states x 8).

Per condition (95% bootstrap CI over states, 2000 resamples, paired across conditions):
  success   training-regime success rate (success_once)
  info      fraction of informative groups (neither 0/8 nor 8/8)
  s2        mean within-group outcome variance (ddof 1)
  disc      discovery rate: over the base-failure set F, fraction of states with >= 1/8 success.
            F (pre-registered) = states with 0 successes in 16 base rollouts (mu = 0, residual off, xi independent):
            T045 init cond C (8) + this sweep's B0 (8). Secondary sets reported: F_C8 (T045 C 0/8 only).
Paired differences vs rho = 0 at the same sigma. Reproduction check: rho = 0 vs T046 S15 / S20 per-episode outcomes.
GO rule (pre-registered, L1 decides): a rho > 0 condition qualifies if, vs rho = 0 at the same sigma (point estimates),
  (d_info >= 0.08 or d_disc >= 0.08) and d_success >= -0.03. Among qualifiers pick the highest info (ties: higher disc,
  then larger rho). None -> STOP suggestion.
usage: python -m vla_residual.analyze_t056 --dir /outputs/StochRL/t056/sweep [--ko /outputs/StochRL/t056/sweep_ko.md]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

T045_C = "/outputs/StochRL/t045/stage1/init/episodes.jsonl"
T046 = "/outputs/StochRL/t046/stage1/episodes.jsonl"
SIG = {"S15": -1.5, "S20": -2.0}


def load(path):
    by = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        r = json.loads(line)
        by[r["cond"]][r["eid"]].append(int(r["once"]))
    return by


def stats(y, fmask):
    k = y.sum(1)
    n = y.shape[1]
    disc = float((k[fmask] > 0).mean()) if fmask.any() else float("nan")
    return dict(success=y.mean(), info=((k > 0) & (k < n)).mean(), s2=y.var(1, ddof=1).mean(), disc=disc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ko", default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    meta = json.loads((d / "meta.json").read_text())
    eids = meta["eids"]
    by = load(d / "episodes.jsonl")
    c45 = load(T045_C)["C"]
    b0 = np.array([c45[e] + by["B0"][e] for e in eids], float) if "B0" in by else np.array([c45[e] for e in eids], float)
    F = b0.sum(1) == 0
    F_C8 = np.array([sum(c45[e]) == 0 for e in eids])
    conds = [c for c in meta["conds"] if c in by and c != "B0"]
    Y = {c: np.array([by[c][e] for e in eids], float) for c in conds}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(eids), len(eids)) for _ in range(a.n_boot)]
    K = ("success", "info", "s2", "disc")
    res = dict(F=dict(n=int(F.sum()), eids=[e for e, f in zip(eids, F) if f], b0_n=int(b0.shape[1]),
                      b0_success=float(b0.mean())),
               F_C8=dict(n=int(F_C8.sum()), eids=[e for e, f in zip(eids, F_C8) if f]))

    def ci(vals):
        v = np.array(vals, float)
        v = v[~np.isnan(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]

    for c in conds:
        pt = stats(Y[c], F)
        bs = [stats(Y[c][i], F[i]) for i in idx]
        r = {k: dict(est=float(pt[k]), ci=ci([b[k] for b in bs])) for k in K}
        r["disc_F_C8"] = float(stats(Y[c], F_C8)["disc"])
        r["rho"], r["logstd"] = meta["conds"][c]["rho"], meta["conds"][c]["logstd"]
        ref = "R0" + c[-3:]
        if c != ref and ref in Y:
            pr = stats(Y[ref], F)
            r["vs_rho0"] = {}
            for k in K:
                diff = [stats(Y[c][i], F[i])[k] - stats(Y[ref][i], F[i])[k] for i in idx]
                r["vs_rho0"][k] = dict(est=float(pt[k] - pr[k]), ci=ci(diff))
        res[c] = r
    # reproduction vs T046 (same eps stream, same order)
    t46 = load(T046)
    rep = {}
    for c, t in (("R0S15", "S15"), ("R0S20", "S20")):
        if c in by and t in t46:
            a_ = np.array([by[c][e] for e in eids])
            b_ = np.array([t46[t][e] for e in eids])
            rep[c] = dict(t046=t, episodes_equal=int((a_ == b_).sum()), n=int(a_.size),
                          success_here=float(a_.mean()), success_t046=float(b_.mean()))
    res["repro_t046"] = rep
    # GO rule
    qual = []
    for c in conds:
        v = res[c].get("vs_rho0")
        if v is None:
            continue
        ok = (v["info"]["est"] >= 0.08 - 1e-9 or v["disc"]["est"] >= 0.08 - 1e-9) and v["success"]["est"] >= -0.03 - 1e-9
        res[c]["qualifies"] = bool(ok)
        if ok:
            qual.append(c)
    pick = max(qual, key=lambda c: (res[c]["info"]["est"], res[c]["disc"]["est"], res[c]["rho"])) if qual else None
    res["_rule"] = dict(qualifiers=qual, suggested=pick, decision="GO " + pick if pick else "STOP")
    (d / "sweep.json").write_text(json.dumps(res, indent=1))

    def f(r, k):
        x = r[k]
        return f"{x['est']:.3f} [{x['ci'][0]:.2f}, {x['ci'][1]:.2f}]" if x["ci"][0] is not None else f"{x['est']:.3f}"

    def g(r, k):
        x = r["vs_rho0"][k]
        return f"{x['est']:+.3f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]" if x["ci"][0] is not None else f"{x['est']:+.3f}"

    L = ["# T056 1단계 sweep 결과 (AR(1) 탐색 noise, μ=0, train 상태 24개 × 그룹 8)", "",
         f"- 원자료: `{d}/episodes.jsonl`, 요약: `{d}/sweep.json`. 분석: `vla_residual/analyze_t056.py`.",
         "- 학습 조건: π0.5 noise 독립, residual noise on. ξ 스트림은 T046과 같다(ρ=0이 T046 S15/S20과 같은 draw).",
         f"- 기저 실패 집합 F: B0(μ=0, residual off) 16회(T045 C 8 + 이번 B0 8) 중 0회 성공인 상태. "
         f"**{res['F']['n']}개** (B0 성공률 {res['F']['b0_success']:.3f}). 참고 F_C8(T045 C만 0/8): {res['F_C8']['n']}개.",
         "- CI: 상태 bootstrap 95% (2000회, 조건 간 paired).", "",
         "| 조건 | ρ | log σ | 학습 중 성공 | 정보 그룹 비율 | 그룹 안 분산 | 발견률(F) | 발견률(F_C8) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        r = res[c]
        L.append(f"| {c} | {r['rho']} | {r['logstd']} | {f(r, 'success')} | {f(r, 'info')} | {f(r, 's2')} | "
                 f"{f(r, 'disc')} | {r['disc_F_C8']:.3f} |")
    L += ["", "## ρ=0 대비 차이 (같은 σ, paired)", "",
          "| 조건 | Δ성공 | Δ정보 그룹 | Δ분산 | Δ발견률 | GO 조건 충족 |", "|---|---|---|---|---|---|"]
    for c in conds:
        r = res[c]
        if "vs_rho0" in r:
            L.append(f"| {c} | {g(r, 'success')} | {g(r, 'info')} | {g(r, 's2')} | {g(r, 'disc')} | "
                     f"{'예' if r.get('qualifies') else '아니오'} |")
    L += ["", "## 재현 확인 (ρ=0 vs T046)", ""]
    for c, v in rep.items():
        L.append(f"- {c} vs T046 {v['t046']}: episode 결과 {v['episodes_equal']}/{v['n']} 일치, "
                 f"성공률 {v['success_here']:.3f} vs {v['success_t046']:.3f}.")
    L += ["", "## 사전 등록 GO 규칙 적용 (판정은 L1)", "",
          "- 규칙: 같은 σ의 ρ=0 대비 (Δ정보 그룹 ≥ 0.08 또는 Δ발견률 ≥ 0.08) 그리고 Δ성공 ≥ −0.03(점추정). "
          "충족 조건 중 정보 그룹 비율 최고.",
          f"- 충족: {', '.join(qual) if qual else '없음'}", f"- 규칙상 제안: **{res['_rule']['decision']}**",
          f"- L1은 `/outputs/StochRL/t056/GO`(내용에 조건 이름, 예: `{pick or 'R8S20'}`) 또는 `STOP`을 만든다. "
          "체인(`vla_residual/submit_t056.sh`)이 GO 파일에서 조건을 읽어 `t056-ou-s0`을 제출한다."]
    if a.ko:
        Path(a.ko).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
