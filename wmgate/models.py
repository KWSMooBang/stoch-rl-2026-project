"""T043 models: decision-level privileged world model f_w, state value V_phi, analytic reward r_hat (plan sec. 2-4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from wmgate.data import BI, NC, SL

ROOT = Path("/workspace/stochrl_t043")
NB, ADIM = 5, 35
GAMMA = 0.99


def mlp(i, o, widths, act=nn.SiLU):
    mods, d = [], i
    for w in widths:
        mods += [nn.Linear(d, w), nn.LayerNorm(w), act()]
        d = w
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Norm(nn.Module):
    """Fixed train-split statistics (buffers)."""

    def __init__(self, st):
        super().__init__()
        for k in ("mu", "sd", "dsd", "amu", "asd"):
            self.register_buffer(k, torch.as_tensor(st[k], dtype=torch.float32))


class WM(nn.Module):
    def __init__(self, st, widths=(256, 256, 256)):
        super().__init__()
        self.n = Norm(st)
        self.net = mlp(NC + NB + ADIM, NC + NB, widths)

    def forward(self, c, b, a):
        """c raw cont [B,34], b binary/prob [B,5], a model-space [B,35] -> (c' raw, logits [B,5])."""
        x = torch.cat([(c - self.n.mu) / self.n.sd, b, (a - self.n.amu) / self.n.asd], -1)
        o = self.net(x)
        return c + o[:, :NC] * self.n.dsd, o[:, NC:]


class VNet(nn.Module):
    def __init__(self, st, widths=(256, 256)):
        super().__init__()
        self.n = Norm(st)
        self.net = mlp(NC + NB, 1, widths, act=nn.ReLU)

    def forward(self, c, b):  # -> logit
        return self.net(torch.cat([(c - self.n.mu) / self.n.sd, b], -1))[:, 0]


# ---------------------------------------------------------------- analytic reward
def st_ind(x, thr, temp, below=True):
    """hard 1[x < thr] (or >) forward, sigmoid straight-through backward."""
    z = (thr - x) / temp if below else (x - thr) / temp
    soft = torch.sigmoid(z)
    hard = (z > 0).float()
    return hard + soft - soft.detach()


def reward_params(cont, bin_, phase):
    """Designed from TRAIN states only (plan sec. 3)."""
    rel = cont[..., SL["obj_plate_rel"]]
    dxy = np.linalg.norm(rel[..., :2], axis=-1)
    h = rel[..., 2]
    v = np.linalg.norm(cont[..., SL["obj_v"]], axis=-1)
    on = bin_[..., BI["on_target"]] > 0.5
    fing = cont[..., SL["qpos"]][..., 6:8].mean(-1)
    return dict(tau_xy=float(np.quantile(dxy[on], 0.95)), h_lo=float(np.quantile(h[on], 0.025)),
                h_hi=float(np.quantile(h[on], 0.975)), tau_v=float(np.quantile(v[on], 0.95)),
                h_rest=float(np.median(h[phase == "approach"])), o_open=float(np.quantile(fing, 0.99)),
                n_on=int(on.sum()))


def r_hat(c, gprob, P, parts=False):
    """c raw cont [B,34] (torch), gprob = grasp probability [B]."""
    obj, grip, plate = c[:, SL["obj_p"]], c[:, SL["grip_p"]], c[:, SL["plate_p"]]
    rel = obj - plate
    dxy = torch.linalg.norm(rel[:, :2] + 1e-9, dim=1)
    h = rel[:, 2]
    dgc = torch.linalg.norm(grip - obj + 1e-9, dim=1)
    v = torch.linalg.norm(c[:, SL["obj_v"]] + 1e-9, dim=1)
    o = c[:, SL["qpos"]][:, 6:8].mean(1)
    g = gprob
    reach = (1 - g) * torch.exp(-dgc / 0.05) + g
    lift = g * torch.clamp((h - P["h_rest"]) / 0.05, 0, 1)
    place = g * torch.exp(-dxy / 0.05)
    in_xy = st_ind(dxy, P["tau_xy"], 0.1 * P["tau_xy"])
    release = in_xy * (1 - g) * torch.clamp(o / P["o_open"], 0, 1)
    hs = 0.1 * (P["h_hi"] - P["h_lo"])
    succ = (in_xy * st_ind(h, P["h_lo"], hs, below=False) * st_ind(h, P["h_hi"], hs)
            * st_ind(g, 0.5, 0.05) * st_ind(v, P["tau_v"], 0.1 * P["tau_v"]))
    r = 0.05 * (reach + lift + place + release) + 1.0 * succ
    if parts:
        return r, dict(reach=reach, lift=lift, place=place, release=release, succ=succ)
    return r


def stats_from(cont, bin_, act, nxt):
    d = nxt - cont
    return dict(mu=cont.mean(0), sd=cont.std(0) + 1e-6, dsd=d.std(0) + 1e-6, amu=act.mean(0), asd=act.std(0) + 1e-6)


def load_params():
    return json.loads((ROOT / "reward_params.json").read_text())
