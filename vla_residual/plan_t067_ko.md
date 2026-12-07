# T067 GRPO 그룹 크기 G 스윕 (RoboTwin adjust_bottle + DR, π0.5 SFT, log σ −1.5, α×1, 27 업데이트)

브랜치 exp/grpo-group-size (exp/robotwin-more fe109b8, 포트 블록 af4bde9 포함에서 분기). 기존 run_t062/run_t065/submit_* 는 손대지 않음.

## 바꾼 것
- `vla_residual/run_t067.sh grpo <seed> <G>`: run_t062.sh 복사본. `algorithm.group_size=G`, `env.train.vla_residual.seed_group=G`.
  업데이트당 episode 64(env 4 × epoch 16) 고정, 초기 상태 수 = 64/G. G=8 은 t059_grpo.yaml 값과 같다 → t059/t060 GRPO 와 같은 설정.
  - rt_core._draw_seeds 는 이미 일반형: G > 4 → 연속 G/4 epoch 이 한 seed, G ≤ 4 → 한 epoch 안에 4/G 개 seed.
  - GPU 0 전용(VR_ALLOWED_GPUS="0", CUDA 전 exit 3), 포트 블록 20000, ckpt /workspace/data0/t067/ckpt, Ray tmp /workspace/data0/t067/r.
- `vla_residual/rlinf_ext.py` `VR_GRPO_LOG=1`: actor 의 "grpo" advantage fn 을 감싸 업데이트마다 `$RUN_DIR/grpo_groups.jsonl` 한 줄
  (G, 그룹별 score, **결과가 모두 같지 않은 그룹 비율 frac_signal**, step-0 advantage). 입출력은 그대로(로그만).
- `vla_residual/t067_metrics.py`: t059_metrics(평가 9/18/27, 학습 중 성공률, clip, |residual|, log σ) +
  base 대비 / t059-adjust_bottle-grpo-s0(G=8) 대비 평가 스텝별 짝지은 차이·bootstrap CI, 신호 그룹 비율 곡선(actor 로그 + episode 로그 교차 확인),
  G=8 기준 run 의 같은 곡선.
- `vla_residual/submit_t067.sh`: 한 번에 하나, 순서 g4 → g16, 하네스가 GPU 0 을 줄 때만 제출(gpu0.lock), 거절 2번 연속 또는 대기 1h 초과 시
  `t067_offrun.sh`(t062_offrun.sh 의 GPU 0 판) 로 하네스 밖 GPU 0. 재시도 run당 5회, 새 ckpt 없이 연속 2회 실패면 정지. 예산 /outputs/StochRL/t067/BUDGET (7.5).
- `t067_smoke_check.py`, `t067_seed_replay.py`: smoke 검증.

## smoke (1 업데이트, seed 0, GPU 0)
| | G=8 | G=4 | G=16 |
|---|---|---|---|
| 그룹 = 같은 초기 상태 | 8/8 | 16/16 | 4/4 |
| actor 그룹 score = episode 결과 | ✓ | ✓ | ✓ |
| advantage 재계산 오차 (그룹 평균 ≈ 0) | 2.6e-6 | 3.9e-6 | 4.3e-6 |
| frac_signal (actor = episode) | 0.375 | 0.50 | 0.50 |
| 학습 rollout 성공률 | 0.42 | 0.45 | 0.36 |
| seed 재생(로그된 episode 길이로) | 16/16 epoch | 16/16 | 16/16 |
| smoke GPU-h | 0.33 | 0.13 | 0.14 |

- G=8 vs t059 GRPO s0: 첫 그룹 seed(57) 같음, 그 뒤 seed 는 갈라짐. 원인: rt_core 는 그룹 seed 와 π0.5 flow noise 를 **같은 generator** 에서 뽑고,
  residual 탐색 노이즈는 rollout worker 에서 seed 없이 뽑힌다(T050) → 그룹 0 결과가 달라(smoke 4/8 vs t059 5/8 성공) π0.5 호출 수가 달라지고 이후 seed 가 밀린다.
  `t067_seed_replay.py` 가 같은 절차로 t059 GRPO s0 의 144 epoch(9 업데이트)과 smoke 16 epoch 의 seed 를 각자 로그된 episode 길이로 **정확히 재현** → 그룹 구성 절차는 동일.
  즉 "같은 seed 면 첫 업데이트 그룹 구성 동일"은 결과가 같을 때만 성립하고, 원래 t059 반복 실행끼리도 성립하지 않는다.
- smoke run 들이 하네스에서 failed 로 찍힌 것은 smoke 설정 때문(T059_TOTAL=1: G=8 은 ckpt 주기 3 이라 ckpt 없음 → RC 6; G=4/16 은 T059_NO_RESUME 이
  ckpt 확인을 0 으로 만듦). RLinf 프로세스는 rc 0, G=4/16 은 global_step_1 ckpt 저장됨.

## 본 학습 (제출)
- `t067-grpo-g4-s0` (G=4, 상태 16) → `t067-grpo-g16-s0` (G=16, 상태 4), 동시에 1개, RUN_HOURS ≤ 4.5, 추정 3.1 GPU-h/run.
- 체인: `nohup setsid vla_residual/submit_t067.sh "t067-grpo-g4-s0:0:4:3.1" "t067-grpo-g16-s0:0:16:3.1" >> /outputs/StochRL/t067/chain.log`
- 예산 7.5 = smoke 0.60 + 2 × ~3.1 (+여유). 체인은 제출 전마다 results.tsv t067-* 합 + 남은 추정 > 상한이면 건너뜀.
- 결과: /outputs/StochRL/runs/t067-grpo-g{4,16}-s0*/metrics.json (vs_base_by_step, vs_g8_by_step, signal, logstd, train, evals).

## 주의 (기존 동작, 바꾸지 않음)
- RoboTwin reset 이 물체 불안정으로 seed 를 다음 값으로 바꾸는 경우가 학습 중에도 있다(t059 GRPO s0 stdout 에 train 재시도 ~480회).
  그 env 만 다른 초기 상태가 되므로 그룹 안 일부 episode 가 다른 상태일 수 있다. train_episodes.jsonl 에는 요청한 seed 가 찍힌다.
  t059(G=8) 기준과 같은 동작이라 비교를 위해 그대로 둔다.
