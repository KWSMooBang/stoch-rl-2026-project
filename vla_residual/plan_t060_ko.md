# T060 RoboTwin 추가 실험 (A3 clean, A2 분산 분해, A1 seed, C1 σ sweep)

브랜치 `exp/robotwin-ext`(`origin/exp/robotwin-residual` 6265854에서 분기). 과제는 adjust_bottle + DR(rand), π0.5 SFT base이고 T059와 같다.
GPU 0만 쓴다. `/outputs/StochRL/t058/GPU0_RESERVED`는 그대로 둔다.

## 1. 코드 (T059 대비 추가분)
| 파일 | 내용 |
|---|---|
| `vla_residual/t060_offharness.sh` | 하네스 밖 GPU 작업 래퍼. `flock /outputs/StochRL/gpu0.lock` 안에서, GPU 0 여유 ≥ 20 GB이고 StochRL t06x run이 queued·running 0개일 때만 시작한다(잠금 전후에 두 번 확인). 시작·끝·벽시계를 `t060/offharness.log`에 적는다. |
| `vla_residual/t060_clean_eval.sh` | A3. `final_eval.py`(RLinf 평가 전용 진입점)를 run_t059.sh 경로로 돌린다. `env.{eval,train}.vla_residual.dr=clean`이고, held-out 128, seed·noise는 T059 eval과 같다. |
| `vla_residual/t060_decomp.py` | A2 분산 분해 측정 도구(아래 3절) |
| `vla_residual/t060_analyze.py` | `clean`: base와 짝지은 차이와 bootstrap CI. `decomp`: T045 analyze 방식에 결정성 확인을 더했다. |
| `vla_residual/submit_t060.sh` | 하네스 체인. 제출 조건은 (a) 하네스가 줄 가장 낮은 빈 GPU가 0, (b) t06x run queued·running 0개, (c) `flock -n gpu0.lock` 성공이다. 상한은 `t060/BUDGET`(제출마다 다시 읽음)이다. spec에 gate 파일이 있으면 그 파일이 생길 때까지 기다린다(C1 = `t060/GO_C1`). |
| `run_t059.sh` | Ray tmp 루트를 `T059_RAY_ROOT`로 바꿀 수 있게 했다(T060 = `/workspace/data0/t060/r`). metrics에 `--ckpt_dir`를 넘긴다. 기본 동작은 바뀌지 않는다. |
| `t059_metrics.py` | `--ckpt_dir`가 있으면 ckpt(3 업데이트마다)의 `actor_logstd` 평균·최소·최대를 `metrics.json`의 `logstd`에 넣는다(C1 log σ 추이). |
- σ 초기값 config는 이미 있는 `actor.model.vr_init.init_logstd`이다(`vla_residual/rlinf_ext.py`가 MLPPolicy `actor_logstd`를 이 값으로 채운다). C1은 hydra override로 넘긴다.
- T059의 OOM 대책을 그대로 쓴다. env 4 × 16 epoch, GRPO group 8 = 연속 2 epoch, 3 업데이트마다 ckpt와 자동 재개, 9 업데이트마다(eval 시점) Ray와 RLinf를 새로 띄운다. Ray tmp는 data0, ckpt는 `/workspace/data0/t060/ckpt/<run>`이다.

## 2. A3 clean 평가 — 끝남 (`clean_eval_ko.md`)
- base 0.867, GRPO s0 0.891(+0.023 [−0.031, +0.078]), PPO s0 0.898(+0.031 [−0.023, +0.086]). once와 end가 같다.
- 검증: base 앞 64 seed가 T058 clean n64와 once 64/64 일치(0.859 = 0.859)

## 3. A2 분산 분해 방법 (`decomposition_ko.md`에 결과)
- **ξ(π0.5 flow noise) 제어**: RLinf openpi `PI0Pytorch.sample_actions`는 x₁ = `noise`에서 시작해 Euler 5 step으로 flow ODE를 적분한다. SDE 항이 없고 `preprocess_observation(train=False)`라 augmentation도 없다. 그래서 관측이 정해지면 chunk는 초기 noise [50, 32]의 결정적 함수다.
  - 제어 지점: `FrozenPi05.act(obs, noise)`에 넘기는 텐서. 도구가 `ResidualRoboTwinEnv._noise`를 바꿔 끼운다.
  - 공유: (상태 seed, 결정 번호)로 seed한 텐서 하나를 group 8명 모두에 준다.
  - 독립: (상태 seed, 결정 번호, slot)마다 다른 텐서를 준다.
- **ε(residual noise)**: u = μ + σ·ε. ε는 (상태, slot, 결정)으로 seed하고, A와 B가 같은 흐름을 쓴다(짝지음). 끔 = u = μ.
- 조건 A–D는 명세와 같다. D2 = 앞 4개 상태에서 D를 한 번 더 돌린 것이다(결정성 확인).
- RLinf env 클래스(train split, 성공하면 종료)를 그대로 쓰고 env는 4개다. group 8 = 같은 train seed로 4 env를 연속 2번 reset한다(T059 학습과 같다).
- 상태: train seed 16개(`train_seeds.json`에서 seed 60으로 뽑음). 정책은 (i) init(μ=0, log σ −1.5), (ii) t059 GRPO s0 step 27(log σ ≈ −1.50)이다. 결과는 success_once(GRPO 보상)다.
- smoke(init, 상태 1개): D 8명 모두 결정마다 base chunk 서명이 같고, D2도 비트 단위로 같다(결과 8/8 = 8/8). A는 4/8이었다. group 하나에 약 20 s가 걸린다.

## 3b. A2 결과 요약
- ε가 없으면 π0.5 flow noise ξ만으로는 group 안 분산이 거의 0이다(s² 0.008/0.013, advantage 0 group 94%). ξ 효과 A−B ≈ 0이고, ε 효과 B−D = 0.107(init)/0.066(GRPO 27)이다. D는 정확히 0이고 반복도 32/32 비트 단위로 일치한다.

## 4. 학습 제출 (하네스 체인 `submit_t060.sh`, 이 순서로)
| run_id | 설정 | gate |
|---|---|---|
| `t060-grpo-s1` | t059 GRPO s0와 같고 seed 1(actor.seed, env.train.seed) | 없음 |
| `t060-grpo-s2` | seed 2 | 없음 |
| `t060-grpo-sig25-s0` | seed 0, `actor.model.vr_init.init_logstd=-2.5` | `/outputs/StochRL/t060/GO_C1` |
| `t060-grpo-sig05-s0` | seed 0, `actor.model.vr_init.init_logstd=-0.5` | `GO_C1` |
- 27 업데이트 × 64 episode, eval은 9/18/27에 held-out 128(DR rand, T059와 같은 seed·noise)이다. 최종 = step 27, `t059/base/eval_episodes.jsonl`과 seed별로 짝짓는다.
- 기록: `metrics.json`(eval 곡선, 업데이트별 train 성공, ckpt별 log σ)
- 실패하면 `-rN`으로 다시 내고 마지막 ckpt에서 재개한다. 최대 5회이고, 진전 없이 2번 실패하면 포기한다. GPU 0이 아니면 exit 3을 내고 다시 낸다.

## 5. 예산 (상한 14.0 GPU-h)
- 하네스 밖 실측: A3 0.39 + A2 smoke 0.04 + A2 본 측정 1.53 = **1.96**(`offharness.log`)
- run 추정: T059 GRPO s0 실측 2.90 → run당 3.0, 4 run 12.0
- 체인 상한 `/outputs/StochRL/t060/BUDGET` = 14.0 − 1.96 = **12.04**. 제출 전마다 used(results.tsv t060-*) + 남은 추정이 상한을 넘으면 그 run은 건너뛴다(`t060/SKIPPED`). C1 두 번째 run은 여유가 거의 없다.
