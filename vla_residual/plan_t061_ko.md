# T061 RoboTwin residual RL on the OpenVLA-OFT base: stage 1 (porting gate)

Branch `exp/robotwin-oft` (from `origin/exp/robotwin-residual` 6265854). Code:
- `vla_residual/rt_core.py`: `RT_POLICY=oft`, `RT_TASK=<task>` select the base. The default is pi0.5 adjust_bottle, so T058–T060 behave as before.
- `vla_residual/rt_oft.py`: frozen OFT wrapper and numpy center crop.
- `t061_checks.py`, `t061_stats.py`, `t061_crop_check.py`
- Off-harness wrappers that hold gpu0.lock: `t061_py.sh`, `t061_gpu_batch.sh`, `t061_stage1_C.sh`, `t061_smoke.sh`
- `run_t061.sh`, `submit_t061.sh`, `configs/t061_grpo.yaml`, `configs/t061_alpha_<task>.txt`, `feat_stats_oft_<task>.npz`

## 1. Install and checkpoints
- HF `RLinf/RLinf-OpenVLAOFT-RoboTwin-SFT-{place_container_plate,handover_block}`: 15.15 GB each (bf16, 4 shards + proprio projector) → `/workspace/data0/t061/ckpt/`
- **venv: reuses the T058 venv (`/workspace/data0/t058/venv`) as is; no package in it was changed.** Additions live only in `/workspace/data0/t061/pylib`, which goes on PYTHONPATH:
  - `prismatic`: copied from the `prismatic/` folder of openvla-oft `RLinf/v0.1` (the version RLinf's install.sh installs for robotwin). The package `__init__` files and `rlds/utils/data_utils.py` import the TF/dlimp training stack, so they were swapped for stubs (originals kept as `*.orig`). The inference path (`extern.hf`, `models.projectors`, `vla.constants`) is unchanged.
  - `timm==0.9.10`: prismatic refuses timm ≥ 1.0 at runtime, and the venv has timm 1.0.31.
- **Attention (important)**: openvla-oft depends on the `moojink/transformers-openvla-oft` (4.40.1) fork. In that fork Llama SDPA attention is **bidirectional**: the mask is the last row of the causal+pad mask copied to every query, i.e. all non-pad keys. Stock transformers 4.57 (the venv's version, required by RLinf) would apply a causal mask.
  - `rt_oft` passes the fork's mask explicitly as a 4-D bool mask; 4.57 uses a 4-D mask as is. This matches the fork's semantics exactly (RLinf pads on the right).
  - I did not compare actions against the fork itself at runtime: running code from the cloned fork was blocked by the permission policy. The equivalence is from reading the code.
  - Indirect evidence: causal and bidirectional give mean action differences of 0.15–1.5 rad per joint (place_container_plate, same observation), and with bidirectional the base reproduces the RLinf table (§2).
- **center crop**: RLinf's `center_crop_image` needs tensorflow. TF 2.15 needs protobuf < 5, which cannot coexist with this Ray stack (protobuf 6).
  - Replaced with a numpy port of the same operation (convert_image_dtype → crop_and_resize bilinear over a centered √0.9 square → 224×224 → uint8).
  - Checked against TF 2.15 (installed separately, test process only): **bitwise identical on 10/10 images** (240×320 and 480×640, 0 pixels differ).
- Env settings follow RLinf `robotwin_<task>_grpo_openvlaoft.yaml` + `env/robotwin_<task>.yaml`:
  - embodiment [piper, piper, 0.6], head camera only (no wrist), center crop, demo_randomized (`DR_RAND`, same as the RLinf yaml), mplib
  - step_lim 150 (place_container_plate) / 400 (handover_block)
  - `unnorm_key=<task>_1k`, proprio = qpos (BOUNDS normalization)
- apt: none needed.

## 2. Base reproduction (held-out 128, RLinf eval seeds `eval_seeds.json[task].success_seeds[:128]`, DR rand, 2 envs)
Success is recorded at every sim step without RoboTwin's latch (T058 recorder); once = any time, end = last step.

| Task | once | end | RLinf table (SFT) | Successful decision |
|---|---|---|---|---|
| place_container_plate (6 decisions × 25) | **0.625** (80/128, SE 0.043) | 0.438 (56/128) | 54.69% | – |
| handover_block (16 decisions × 25) | **0.320** (41/128, SE 0.041) | **0.000** (0/128) | 28.13% | 7–9 (out of 16) |

- Both tasks are mid-range success. Both agree with the RLinf numbers to within about 2 SE (RLinf's numbers are under its latch, i.e. once).
- **handover_block end = 0**
  - Its success condition is block on the pad AND right gripper open.
  - After succeeding at decisions 7–9, OFT keeps acting for the remaining 7–9 decisions and undoes that state.
  - This is not a recorder bug: RoboTwin's check_success is called directly.
  - Training (GRPO, success_once reward = terminate at first success) is unaffected. For handover only once is meaningful at eval.
- Files: `base/episodes_{pcp,hb}_direct.jsonl` (per seed), `summary_*`, `stats_*.npz` (features and base chunks)
- These are the reference for the stage-2 paired comparison: the base path (direct) and the in-run residual-0 path agree per seed (§5).

## 3. Determinism (`checks_<task>.json`)
- The OFT in RLinf generates the action as **256-bin discrete tokens via parallel decoding** (all 25×14 tokens in one forward). RLinf eval uses `do_sample=False` = argmax.
  - RLinf's own RL explores by **temperature-1.6 token sampling**. Measured on place_container_plate: std across draws per joint ≈ 0–0.11 rad.
- **Our base = argmax → no sampling noise. The residual Gaussian noise is the only exploration source** (no noise of the ξ kind that pi0.5 has).
- Same observation, 5 repeated calls: **bitwise identical** (both tasks; actions and features).
- Batch-composition effect (bf16):
  - A row computed alone vs. inside a batch of 2 flips the argmax bin in 2.9% (place_container_plate) / 0.7% (handover_block) of entries, max 0.34 / 0.12 rad.
  - Within a run the batch composition is fixed (2 envs, consecutive seeds, same pairs as base direct), so this does not affect paired comparisons.
- Same seeds re-run (8 seeds, second pass in reversed order): outcome agreement once 8/8, end 8/8 (both tasks).

## 4. VRAM (GPU 0, 24 GB)
- OFT weights 15.13 GB.
  - Forward torch peak: 17.1 GB at batch 4 with all 33 hidden states. I changed the call to keep only the last layer (same value, `hidden_states[-1]` = post-norm output) → 16.55 GB at batch 2.
- **4 envs: OOM in a standalone run** (process 23.56 GiB, renderer and context ≈ 5.5 GiB non-torch, 23.64 GiB available).
  - Even with the activation saving, RLinf's actor and rollout processes (about 1.6 GB) would not fit.
- **→ 2 envs, as the spec's fallback.**
  - train: 2 envs × 32 epochs = 64 episodes/update.
  - GRPO group 8 = **4 consecutive epochs × 2 envs on one seed**. RLinf asserts num_envs % env.group_size, so `env.train.group_size=2` and `vla_residual.seed_group=8`.
  - eval: 2 × 64 = held-out 128.
- RLinf smoke device peak: **21.8 GB (place_container_plate) / 22.4 GB (handover_block)** after 1 update + eval. About 1.6–2.2 GB headroom.
  - The T059 renderer creep (+1 GB per 3 updates) is cut by restarting the process every 9 updates. Crash → ckpt resume as in T059 (ckpt every 3 updates, 19 MB).

## 5. Residual port (T058/T059 design)
- **Action**: 14-D joint residual, once per chunk (OFT chunk = 25 steps, confirmed; all 25 executed, as in RLinf). Same Δ for the whole chunk.
  - Clip to [min(URDF limit, base), max(URDF limit, base)] → u = 0 gives exactly the base.
  - Base gripper values stay inside [0, 1] (out-of-range fraction 0).
- **α** = 0.1 × q90 of the within-chunk range (max − min) of the base chunk, per joint, the larger of the two arms. Gripper 0.5 (T058 rule). Base = 768 / 2048 chunks of the held-out 128.
  - place_container_plate: [0.068, 0.189, 0.146, 0.020, 0.089, 0.085, 0.5] × 2 arms
  - handover_block: [0.067, 0.211, 0.179, 0.174, 0.122, 0.221, 0.5] × 2 arms
- **Observation** (4153 = 4096 + 14 + 42 + 1):
  - OFT last Llama layer (layer 32, post-norm), mean over the 256 head-image patch tokens.
    - Layer choice: the action-token logits are read from this layer, and it comes from the same forward at no extra cost (no hook). Same convention as T058 (pi0.5: last VLM layer, head image tokens). Image tokens carry the scene; the chunk itself enters through the summary.
    - Standardized with the base per-dim mean/std, clip ±5 (`feat_stats_oft_<task>.npz`).
  - qpos (14)
  - base chunk summary (a_base[k] − qpos)/scale for k = 0, 12, 24
  - t/T
- Last layer zero-initialized, log σ −1.5, GRPO (sparse success, terminate at first success, γ 0.96 per decision), lr 1e-4, 4 epochs, minibatch 64. All as T059.
- **Checks**
  - residual 0 = base: the RLinf env wrapper (`ResidualRoboTwinEnv`, u = 0) and the direct base path agree per seed on 16 seeds, **once 16/16, end 16/16 (both tasks)**.
  - GRPO group state identity:
    - 2 envs reset on one seed → qpos, head image, instruction and base chunk all max diff 0 (2 seeds × 2 tasks).
    - In RLinf train, all 8 groups (8 consecutive episodes) share one seed.
  - 1-update smoke (RLinf, real size, 64 episodes + short eval + ckpt): rc 0 for both tasks.

## 6. Exploration noise vs. handover_block (important, input for the GO decision)
Train success in a 1-update smoke and informative groups (not all success or all failure), out of 8 groups of 8:

| Task, initial log σ | train success | informative groups / 8 | base (held-out) |
|---|---|---|---|
| place_container_plate, −1.5 | 0.53 | 6 | 0.625 |
| handover_block, −1.5 | **0.03** | **2** | 0.320 |
| handover_block, −2.5 | 0.19 | 5 | |
| handover_block, −3.0 | 0.20 | 6 | |

- handover_block is a long-horizon precision task (16 decisions, handover). At the T058 noise (σ_u ≈ 0.22 → shoulder ~0.05 rad) the base breaks almost completely, and GRPO groups are mostly all-fail (no gradient).
- **Proposal**: start handover_block at initial log σ −2.5 (σ_u 0.08). −3.0 is about the same, and −2.5 explores more. place_container_plate stays at the T058 setting −1.5.
  - If L1 wants to keep −1.5, the run goes as written, but most updates are expected to be advantage 0.

## 7. Time and stage-2 estimate (27 updates × 64 episodes, eval held-out 128 at 9/18/27, 2 envs)
| | update (rollout + training) | eval 128 | run estimate |
|---|---|---|---|
| place_container_plate | ~190 s (episodes stop early at success) | ~600 s | **≈ 2.0 GPU-h** |
| handover_block | ~510–550 s (failing episodes run all 16 decisions) | ~1230 s | **≈ 5.1 GPU-h** (shorter if success rises) |

- Two runs total ≈ 7.1 GPU-h. With resume margin, suggested cap **8.5 GPU-h**.
- Final evaluation = step-27 in-training eval (held-out 128, once·end), paired by seed with the base (§2 files).
- Runs: `t061-place_container_plate-grpo-s0`, `t061-handover_block-grpo-s0`. Chain `submit_t061.sh`, conditions (a) lowest free GPU = 0, (b) t06x active 0, (c) `flock -n gpu0.lock`. Budget `t061/BUDGET`.
  - Chain spec: `<id>:<task>:grpo:0:<h>[:<log σ>]`.

## 8. Stage-1 GPU use (off-harness, `offharness.log`)
1.27 GPU-h (cap 2.5). Includes the failed first tries (A/B: no TF, OOM at 4 envs) at 0.04.
- Waiting for GPU 0 was long: T060's A2 and harness runs took most of 11:00–19:40.
