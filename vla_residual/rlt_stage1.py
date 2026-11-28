"""T042 stage 1: train the RLT token encoder/decoder on the frozen pi0.5 prefix of T017 observations (GPU 0).

pi0.5 is frozen (no vla_loss). Prefix outputs are computed on the fly with the env's own code path (core.VLABase.act,
recorded T017 noise) and kept in host RAM (valid tokens only, bf16; the disk is too full for a prefix cache).
Train = T017 train split; early stopping on val reconstruction loss; test loss is logged for the curve only.
Outputs (--out):
  rlt_ckpt.pt          best RLT state dict (encoder+decoder, fp32) + z_stats (train mean / std of raw z_rl) + cfg
  curve.jsonl          step, train loss, val loss, test loss, lr
  feats_{split}.npz    per observation: eid, d, z_rl (raw), vlm17 img mean (raw, env convention), labels
  stage1_summary.json  timings, settings, chunk sanity check, z statistics
usage: CUDA_VISIBLE_DEVICES=0 python -m vla_residual.rlt_stage1 --out /workspace/stochrl_t042/stage1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from vla_residual import core as V
from vla_residual import rlt as R

T017 = Path("/workspace/stochrl_t017")


def load_goals():
    goals = {}
    for f in ("decisions_0.jsonl", "decisions_250.jsonl"):
        for line in open(T017 / f):
            r = json.loads(line)
            goals[int(r["eid"])] = r["language_goal"]
    return goals


def split_eids(split):
    return [int(x.strip()[2:]) for x in open(T017 / f"split_{split}.txt") if x.strip()]


@torch.no_grad()
def extract(vla, eids, goals, mb_eps=2, log=print):
    """Returns dict of lists: tokens (valid prefix tokens, bf16 cpu), masks [N,968] bool, meta arrays."""
    toks, masks, feat, eid_l, d_l, flag_l, so_l, se_l, cdiff = [], [], [], [], [], [], [], [], []
    t0 = time.time()
    for bi in range(0, len(eids), mb_eps):
        batch = eids[bi:bi + mb_eps]
        rgb, st, nz, desc, chunk = [], [], [], [], []
        for e in batch:
            z = np.load(T017 / "episodes" / f"ep{e:06d}.npz")
            rgb.append(z["rgb"]); st.append(z["state"])
            n = np.concatenate([z["noise"], z["noise"][-1:]], 0)  # obs 16: any noise (only the prefix is used)
            nz.append(n); desc += [goals[e]] * 17; chunk.append(z["chunk_env"][:, :5])
            ss = z["step_success"]
            fl = np.array([False] + [bool(ss[:5 * d].any()) for d in range(1, 17)])
            flag_l.append(fl); so_l += [bool(ss.any())] * 17; se_l += [bool(ss[-1])] * 17
            eid_l += [e] * 17; d_l += list(range(17))
        obs = dict(main_images=torch.from_numpy(np.concatenate(rgb)).cuda(),
                   states=torch.from_numpy(np.concatenate(st)).cuda(), task_descriptions=desc)
        acts, _ = vla.act(obs, torch.from_numpy(np.concatenate(nz)).cuda())
        po, pm = vla.last_prefix
        for i in range(po.shape[0]):
            toks.append(po[i][pm[i]].to(torch.bfloat16).cpu())
        masks.append(pm.cpu())
        feat.append(vla.last_feat_raw.float().cpu())
        a = acts.view(len(batch), 17, 5, 7)[:, :16].cpu().numpy()
        cdiff.append(float(np.abs(a - np.stack(chunk)).max()))
        if bi % 40 == 0:
            log(f"  extract {bi + len(batch)}/{len(eids)} eps {time.time() - t0:.0f}s")
    return dict(tokens=toks, masks=torch.cat(masks), feat=torch.cat(feat).numpy(), eid=np.array(eid_l),
                d=np.array(d_l), flag=np.concatenate(flag_l), success_once=np.array(so_l),
                success_at_end=np.array(se_l), chunk_maxdiff=max(cdiff), wall=time.time() - t0)


def batch_iter(data, idx, bs, dev):
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        yield R.pad_prefix([data["tokens"][i] for i in j], data["masks"][j], dev)


@torch.no_grad()
def eval_loss(model, data, bs, dev):
    model.eval()
    tot, n = 0.0, 0.0
    idx = np.arange(len(data["tokens"]))
    for x, m in batch_iter(data, idx, bs, dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = R.rlt_loss_compact(model, x, m)
        w = float(m.sum())  # loss is a mean over valid tokens x dims -> weight by valid tokens
        tot += float(loss) * w; n += w
    model.train()
    return tot / n


@torch.no_grad()
def mean_baseline(train, data):
    """MSE of predicting every valid token by the train per-dim mean of valid tokens (scale reference)."""
    s = torch.zeros(2048, dtype=torch.float64); n = 0
    for t in train["tokens"]:
        s += t.double().sum(0); n += t.shape[0]
    mu = (s / n).float()
    se, k = 0.0, 0
    for t in data["tokens"]:
        se += float(((t.float() - mu) ** 2).sum()); k += t.numel()
    return se / k


@torch.no_grad()
def encode_all(enc, data, bs, dev):
    out = []
    for x, m in batch_iter(data, np.arange(len(data["tokens"])), bs, dev):
        out.append(R.encode(enc, x, m).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/stochrl_t042/stage1")
    ap.add_argument("--n_train_eps", type=int, default=350)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--time_budget_min", type=float, default=45.0, help="stop training after this wall time")
    ap.add_argument("--bench", action="store_true", help="extract 4 eps + 20 train steps, report speed, exit")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / ("bench.log" if a.bench else "stage1.log"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    dev = torch.device("cuda")
    torch.manual_seed(0); np.random.seed(0)
    T0 = time.time()
    summ = dict(args=vars(a), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), rlt_kw=R.RLT_KW)
    os.environ.setdefault("RC_POLICY_MB", "8")
    vla = V.get_vla()
    vla.keep_prefix = True
    goals = load_goals()
    sp = {s: split_eids(s) for s in ("train", "val", "test")}
    if a.bench:
        sp = {"train": sp["train"][:4], "val": sp["val"][:2], "test": sp["test"][:2]}
    else:
        sp["train"] = sp["train"][:a.n_train_eps]
    data = {}
    for s in ("train", "val", "test"):
        log(f"[stage1] extract {s}: {len(sp[s])} eps")
        data[s] = extract(vla, sp[s], goals, log=log)
        nv = np.array([t.shape[0] for t in data[s]["tokens"]])
        log(f"[stage1] {s}: {len(nv)} obs, valid tokens {nv.min()}-{nv.max()} (mean {nv.mean():.1f}), "
            f"chunk max|diff| vs T017 {data[s]['chunk_maxdiff']:.2e}, {data[s]['wall']:.0f}s")
        summ[f"extract_{s}"] = dict(n_obs=len(nv), valid_min=int(nv.min()), valid_max=int(nv.max()),
                                    valid_mean=float(nv.mean()), chunk_maxdiff_vs_t017=data[s]["chunk_maxdiff"],
                                    wall_s=data[s]["wall"], prefix_len=int(data[s]["masks"].shape[1]))
    assert data["train"]["masks"].shape[1] == R.PREFIX_LEN, data["train"]["masks"].shape
    # free pi0.5 (stage 1 only trains the RLT module)
    V._VLA = None
    del vla
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    summ["peak_gb_extract"] = torch.cuda.max_memory_allocated() / 1e9
    summ["mem_after_free_gb"] = torch.cuda.memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()

    model = R.build_rlt().to(dev).train()
    npar = sum(p.numel() for p in model.parameters())
    log(f"[stage1] RLT params {npar / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * p))

    # exact-equivalence check of the compact forward against RLinf's full-length modules (random init + val batch)
    x, m = next(batch_iter(data["val"], np.arange(4), 4, dev))
    summ["compact_check_init"] = R.test_compact(model.eval(), x, m)
    model.train()
    log(f"[stage1] compact vs full (init): {summ['compact_check_init']}")
    for s in ("val", "test"):
        summ[f"mean_baseline_mse_{s}"] = mean_baseline(data["train"], data[s])
    log(f"[stage1] mean-token baseline MSE val {summ['mean_baseline_mse_val']:.4f} test {summ['mean_baseline_mse_test']:.4f}")
    curve = open(out / ("bench_curve.jsonl" if a.bench else "curve.jsonl"), "w")
    ntr = len(data["train"]["tokens"])
    rng = np.random.default_rng(0)
    step, best, bad, run_loss = 0, float("inf"), 0, []
    t_train = time.time()
    stop_reason = "max_steps"
    max_steps = 20 if a.bench else a.max_steps
    while step < max_steps:
        perm = rng.permutation(ntr)
        for x, m in batch_iter(data["train"], perm[: ntr - ntr % a.bs], a.bs, dev):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = R.rlt_loss_compact(model, x, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss.append(float(loss)); step += 1
            if step == 5:
                torch.cuda.synchronize(); t5 = time.time()
            if a.bench and step == max_steps:
                torch.cuda.synchronize()
                summ["bench_s_per_step"] = (time.time() - t5) / (max_steps - 5)
                summ["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
                log(f"[bench] {summ['bench_s_per_step']:.3f} s/step (bs {a.bs}), peak {summ['peak_gb']:.1f} GB, "
                    f"loss {np.mean(run_loss[-5:]):.4f}")
                break
            if step % a.eval_every == 0 or step == max_steps:
                vl = eval_loss(model, data["val"], 32, dev)
                tl = eval_loss(model, data["test"], 32, dev)
                rec = dict(step=step, train=float(np.mean(run_loss)), val=vl, test=tl, lr=lr_at(step), gn=float(gn),
                           min=round((time.time() - t_train) / 60, 2))
                run_loss = []
                curve.write(json.dumps(rec) + "\n"); curve.flush()
                log(f"[stage1] {rec}")
                if vl < best - 1e-5:
                    best, bad = vl, 0
                    torch.save(dict(rlt=model.state_dict(), step=step, val=vl, test=tl, rlt_kw=R.RLT_KW),
                               out / "rlt_ckpt.pt")
                else:
                    bad += 1
                    if bad >= a.patience:
                        stop_reason = f"early_stop (patience {a.patience})"; step = max_steps
                if (time.time() - t_train) / 60 > a.time_budget_min:
                    stop_reason = f"time_budget {a.time_budget_min} min"; step = max_steps
            if step >= max_steps:
                break
    if a.bench:
        summ["wall_s"] = time.time() - T0
        (out / "bench.json").write_text(json.dumps(summ, indent=1))
        return
    summ.update(stop_reason=stop_reason, train_steps_done=step, train_min=(time.time() - t_train) / 60)
    log(f"[stage1] stop: {stop_reason}")
    # ---- best checkpoint -> z_rl for all splits, train stats
    ck = torch.load(out / "rlt_ckpt.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["rlt"]); model.eval()
    x, m = next(batch_iter(data["val"], np.arange(4), 4, dev))
    summ["compact_check_best"] = R.test_compact(model, x, m)
    log(f"[stage1] compact vs full (best): {summ['compact_check_best']}")
    Z = {s: encode_all(model.encoder, data[s], 32, dev) for s in ("train", "val", "test")}
    mu = Z["train"].mean(0); sd = Z["train"].std(0)
    sd_floor = np.maximum(sd, 1e-6)
    ck["z_stats"] = dict(mean=mu.astype(np.float32), std=sd_floor.astype(np.float32), n=len(Z["train"]))
    torch.save(ck, out / "rlt_ckpt.pt")
    zs = {}
    for s in ("train", "val", "test"):
        D = data[s]
        np.savez(out / f"feats_{s}.npz", eid=D["eid"], d=D["d"], z_rl=Z[s].astype(np.float32),
                 vlm17=D["feat"].astype(np.float32), flag=D["flag"], success_once=D["success_once"],
                 success_at_end=D["success_at_end"])
        z = (Z[s] - mu) / sd_floor
        cz = Z[s] - Z[s].mean(0)
        ev = np.linalg.svd(cz[:2000], compute_uv=False) ** 2
        ev = ev / ev.sum()
        zs[s] = dict(raw_std_median=float(np.median(Z[s].std(0))), raw_std_min=float(Z[s].std(0).min()),
                     raw_std_max=float(Z[s].std(0).max()), raw_norm_mean=float(np.linalg.norm(Z[s], axis=1).mean()),
                     std_frac_clipped=float((np.abs(z) > R.ZCLIP).mean()),
                     eff_rank_participation=float(1.0 / (ev ** 2).sum()), top1_var_frac=float(ev[0]),
                     top10_var_frac=float(ev[:10].sum()))
    summ.update(best_step=ck["step"], best_val=ck["val"], best_test=ck["test"], z_stats=zs,
                ckpt=str(out / "rlt_ckpt.pt"), total_wall_min=(time.time() - T0) / 60,
                peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    (out / "stage1_summary.json").write_text(json.dumps(summ, indent=1))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
