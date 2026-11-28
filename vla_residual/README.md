# vla_residual — T022 residual RL on frozen pi0.5 (RLinf PPO / GRPO / SAC / CrossQ / DAgger)

Design, validation and budget: `design_ko.md` (copy of `/outputs/StochRL/t022/design_ko.md`).

- `core.py` — `ResidualVLAEnv` (RLinf env interface; frozen pi0.5 + VLM-17 feature inside the env, 7-D residual per
  decision, sparse success reward, held-out / train episode splits), `ScriptedExpert` (privileged pick-and-place).
- `rlinf_ext.py` — loaded in every Ray worker via `RLINF_EXT_MODULE`: env class swap, MLP init (zero last layer,
  initial log-std), scripted-expert passthrough for DAgger, SAC/CrossQ actor anchor, obs whitelist for `expert_u`.
- `configs/` — `t022_{ppo,grpo,sac,crossq,dagger}.yaml` + shared env block.
- `run.sh <algo> <seed> [overrides]` — GPU 0/1 guard, dedicated Ray head, patch 0001, metrics.
- `validate.py --mode {b0,expert,upper,units}` — pre-training checks (single process).
- `run_t030.sh <grpo|ppo|vla-b03> <seed>` / `submit_t030.sh` — T030 seed replication (GPU 0 only; delegates to
  `run.sh` / `run_t024.sh`, no training-code change; see `plan_t030_ko.md`, `t030_config_diff.txt`).
- `run_t032.sh e0 <seed>` / `submit_t032.sh` — T032 E0 (GRPO, `vla_residual.zero_vlm=True`: VLM feature block of the
  obs = 0; GPU 0 only). `validate_t032.py` unit test, `analyze_t032.py` paired preservation / recovery analysis;
  see `plan_t032_ko.md`, `t032_config_diff.txt`.
- `submit_chain.sh` — harness submission only when GPU 0/1 is free; resubmits refused runs as `-rN`.
- T044 reset-bank curriculum (GRPO E2 + start states from T017 train-split snapshots, per-group category C0 50 % /
  C1-C4 12.5 % each; train env only): `reset_bank.py` (bank build + row-wise snapshot restore), `t044_bank.json`,
  `run_t044.sh <seed>` / `submit_t044.sh` (GPU 0 only, seed-0 GO/STOP gate), `validate_t044.py` (restore fidelity,
  group identity, all-C0 = E2), `analyze_t044.py` (per-category train success, zero-advantage groups),
  `config_diff_t044.py` / `t044_config_diff.txt`; see `plan_t044_ko.md`.
