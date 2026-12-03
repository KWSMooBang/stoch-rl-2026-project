"""T057 stage-1 (5): DAgger expert labels from RLinf auto-saved replay (forward_inputs model_action = expert_u).

Reports per action dim: label space (u = atanh(s) for squash tanh), saturation |s| >= 0.99, label variance, and how
well the student's input "states" can predict the label: MLP (3x256 tanh, as the student) fitted in u-space (= the
RLinf DAgger loss) vs s-space, held-out R^2 and, for the gripper, sign agreement of the executed gripper residual.
usage: python -m vla_residual.t057_dagger_labels <replay_dir> [--json out.json]
"""
import argparse
import glob
import json
import os

import torch
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--json", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.replay_dir, "**", "*.pt"), recursive=True))
    X, Y = [], []
    for f in files:
        tr = torch.load(f, map_location="cpu", weights_only=False)
        fi = tr["forward_inputs"]
        X.append(fi["states"].float().reshape(-1, fi["states"].shape[-1]))
        Y.append(fi["model_action"].float().reshape(-1, 7))
    X, Y = torch.cat(X), torch.cat(Y)
    S = torch.tanh(Y)
    n = len(X)
    print(f"{len(files)} trajectories, {n} labelled decisions")
    R = dict(n=n, u_absmax=float(Y.abs().max()), dims={})
    for j in range(7):
        R["dims"][j] = dict(u_mean=round(float(Y[:, j].mean()), 4), u_std=round(float(Y[:, j].std()), 4),
                            s_mean=round(float(S[:, j].mean()), 4), s_std=round(float(S[:, j].std()), 4),
                            sat=round(float((S[:, j].abs() >= 0.99).float().mean()), 4),
                            zero=round(float((S[:, j].abs() < 1e-3).float().mean()), 4))
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    tr_i, te_i = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for space in ("u", "s"):
        T = Y if space == "u" else S
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(X.shape[1], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                          nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 7)).to(dev)
        opt = torch.optim.Adam(m.parameters(), lr=3e-4)
        Xt, Tt = X[tr_i].to(dev), T[tr_i].to(dev)
        for ep in range(a.epochs):
            p = torch.randperm(len(Xt), device=dev)
            for k in range(0, len(Xt), 256):
                b = p[k:k + 256]
                loss = (m(Xt[b]) - Tt[b]).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            pr = m(X[te_i].to(dev)).cpu()
            pr_s = torch.tanh(pr) if space == "u" else pr.clamp(-1, 1)
        tgt_s = S[te_i]
        r2 = 1 - (pr_s - tgt_s).pow(2).mean(0) / tgt_s.var(0).clamp(min=1e-8)
        mse_u = (pr - T[te_i]).pow(2).mean() if space == "u" else None
        # gripper: executed command flips the base when |alpha_g * s| > 1 (alpha_g = 2) in the right direction;
        # compare the "flip" decision sign(s) * (|s| > 0.5) between prediction and label
        fl_p = torch.sign(pr_s[:, 6]) * (pr_s[:, 6].abs() > 0.5)
        fl_t = torch.sign(tgt_s[:, 6]) * (tgt_s[:, 6].abs() > 0.5)
        R[f"fit_{space}"] = dict(r2_s=[round(float(x), 4) for x in r2],
                                 mse_s=round(float((pr_s - tgt_s).pow(2).mean()), 5),
                                 mse_u=None if mse_u is None else round(float(mse_u), 5),
                                 grip_flip_agree=round(float((fl_p == fl_t).float().mean()), 4),
                                 grip_label_flip_rate=round(float((fl_t != 0).float().mean()), 4),
                                 grip_pred_flip_rate=round(float((fl_p != 0).float().mean()), 4),
                                 pred_s_abs=[round(float(x), 4) for x in pr_s.abs().mean(0)])
    print(json.dumps(R, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
