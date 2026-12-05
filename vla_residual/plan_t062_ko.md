# T062 RoboTwin π0.5 추가 run (PPO seed, α ablation, σ sweep seed 1)

브랜치 `exp/robotwin-more`(`exp/robotwin-ext` 2400bee에서 분기). 과제는 adjust_bottle + DR(rand), π0.5 SFT base이고 T059/T060과 같다.
짝지은 base는 `/outputs/StochRL/t059/base/eval_episodes.jsonl`(held-out 128, once 0.492 / end 0.469)이다.

## 1. 코드 (T060 대비 추가분)
| 파일 | 내용 |
|---|---|
| `vla_residual/rt_core.py` | `vla_residual.alpha_scale`(기본 1.0)을 추가했다. 1.0이 아니면 α 14차원(관절과 그리퍼) 모두에 곱한다. 1.0이면 곱셈 자체를 건너뛴다. 실제로 쓴 α 벡터를 `$VR_LOG_DIR/alpha_{train,eval}.json`에 남긴다. |
| `configs/env/vla_residual_robotwin.yaml` | `alpha_scale: 1.0` 기본값(RLinf hydra override에는 yaml 기본값이 있어야 한다) |
| `vla_residual/t059_metrics.py` | 업데이트별 train `res_abs`(|tanh u| 평균)와 `clip`(clip된 action 비율), eval별 `clip`. **`final_vs_base`**: step 27 once/end와 base의 seed별 짝지은 차이, paired bootstrap 95% CI(10000), 승/패 수. `alpha`: 실제 α 벡터. |
| `vla_residual/run_t062.sh` | `run_t059.sh` 사본이다. 바뀐 것은 GPU 가드 {0,4,5}뿐이다(명세 수정 절). 실행 중인 run_t059.sh를 건드리지 않으려고 따로 뒀다. |
| `vla_residual/submit_t062.sh` | 하네스 체인. 명세 순서로 제출하고, spec마다 백그라운드 worker가 재시도를 맡는다. 조건은 (a) 하네스가 줄 GPU ∈ `T062_GPUS`, (b) t06x queued·running < `MAX_PAR`, (c) 그 GPU의 `flock -n gpu<G>.lock`이다. 예산은 used + 진행 중 추정 + 이번 추정 ≤ `t062/BUDGET`이다. 재시도 상한은 5회이고, 새 ckpt 없이 2회 연속 실패하면 멈춘다. refuse 뒤에는 2.5분 쉰다. |
| `vla_residual/t062_gpujob.sh` | 하네스 밖 작업 래퍼. 0/4/5 중 여유가 20 GB 이상인 GPU를 골라 그 GPU의 lock으로 감싼다(명세 수정 절). |
| `vla_residual/t062_offharness.sh` | GPU 0 전용 래퍼(T060과 같다). smoke에 썼다. |
| `vla_residual/t062_alpha_check.py` | α 배율 CPU 검증(아래 2절) |

T059/T060의 OOM 대책을 그대로 쓴다. env 4 × 16 epoch, GRPO group 8 = 연속 2 epoch, 3 업데이트마다 ckpt와 자동 재개, 9 업데이트마다 Ray와 RLinf를 새로 띄운다. Ray tmp는 `/workspace/data0/t062/r`, ckpt는 `/workspace/data0/t062/ckpt/<run>`이다.

## 2. 검증
- **α 배율 = 1.0이면 비트 동일하다** (`t062/alpha_check.json`). rt_core 생성자의 α 줄을 소스에서 그대로 떼어 실행하고 T059 생성(키 없음)과 바이트 단위로 비교했다.
  - 키 없음과 1.0은 같고(True), 곱셈 분기를 타지 않는다.
  - α 밖의 변경은 로그 파일 쓰기 하나뿐이다. RNG를 쓰지 않고 계산 경로도 바꾸지 않는다.
- ×0.5와 ×2는 모든 차원에서 비율이 정확히 0.5와 2.0이다.
  - ×2 α = [0.16, 0.46, 0.42, 0.46, 0.08, 0.16, **1.0**] × 2팔이다. 그리퍼 1.0은 [0,1] 범위 전체이고, clip이 제한한다.
  - ×0.5 α = [0.04, 0.115, 0.105, 0.115, 0.02, 0.04, 0.25] × 2팔이다.
- smoke(α ×2, GRPO, 1 업데이트, GPU 0): 결과는 아래 4절에 있다.

## 3. run (제출 순서)
| run_id | 설정 | gate | 추정 GPU-h |
|---|---|---|---|
| `t062-ppo-s1` | t059 PPO s0와 같고 seed 1(actor.seed, env.train.seed) | 없음 | 3.45 |
| `t062-ppo-s2` | seed 2 | 없음 | 3.45 |
| `t062-grpo-alpha05-s0` | t059 GRPO s0 + `env.{train,eval}.vla_residual.alpha_scale=0.5` | `t062/GO_P2` | 3.1 |
| `t062-grpo-alpha2-s0` | `alpha_scale=2.0` | `GO_P2` | 3.1 |
| `t062-grpo-sig25-s1` | GRPO seed 1, `actor.model.vr_init.init_logstd=-2.5`(T060 C1과 같은 override) | `GO_P2` | 3.1 |
| `t062-grpo-sig05-s1` | seed 1, `init_logstd=-0.5` | `GO_P2` | 3.2 |
- 27 업데이트 × 64 episode이고, eval은 9/18/27에 held-out 128(DR rand)이다. 최종은 step 27이다. `metrics.json`의 `final_vs_base`에 once·end의 짝지은 차이와 CI가 들어간다.
- 추정치는 실측에서 잡았다. T059 PPO s0 3.45, GRPO 2.90–3.20(T060).

## 4. smoke 결과 (α ×2, GRPO seed 0, 1 업데이트, GPU 0, `/workspace/data0/t062/scratch/smokeA2`)
- RLinf 구간이 rc 0으로 끝났다. 래퍼 rc 6은 "1 업데이트라 ckpt(3마다)가 없다"는 뜻이고 예상대로다. 0.093 GPU-h, 벽시계 335 s.
- `alpha_train.json`: alpha_scale 2.0이고 α = [0.16, 0.46, 0.42, 0.46, 0.08, 0.16, 1.0] × 2팔이다. 2절의 기대값과 같다.
- train 64 episode
  - once 0.219, |tanh u| 평균 0.174, clip 비율 0.057
  - 참고로 T059 smoke A(α ×1)의 업데이트 1 once는 0.44였다. α ×2는 초기 탐색이 base를 더 많이 망친다.
- GRPO group: 8개 묶음마다 seed가 하나다(8묶음 모두).
- 장치 VRAM 피크 16.9 GB. traceback은 curobo import 하나뿐이고, T059 smoke와 같은 무해한 경고다.
- `t059_metrics.py` 확장 확인: t059 PPO s0 사본에서 final_vs_base가 once 0.703 − 0.492 = +0.211 [+0.141, +0.289], end +0.219 [+0.141, +0.297]로 나왔다. 기존 eval 곡선 값과 같다.

## 5. 예산 (상한 19.5 GPU-h)
- 하네스 밖: smoke α×2 0.093 (`t062/offharness.log`)
- 체인 상한 `t062/BUDGET` = 19.5 − 0.093 ≈ **19.40**
- run 6개 추정 합은 6.9 + 12.5 = 19.4이다. 실측 평균(PPO 3.45, GRPO 약 3.0)이면 약 18.9다. 마지막 run은 여유가 적다. 넘을 것 같으면 체인이 건너뛰고 `t062/SKIPPED`에 적는다.

## 6. GPU
- 명세 수정 절(2026-12-05)은 GPU {0,4,5}에서 run을 최대 3개까지 병렬로 허용했다. 코드는 이를 지원한다(`T062_GPUS`, `MAX_PAR`).
- 그런데 이 세션에서 GPU 4로 smoke를 띄우려 하자 권한 분류기가 거부했다. peer 메시지로 전달된 지시만으로는 승인되지 않는다.
- 그래서 체인을 원래 규칙(GPU 0만, `T062_GPUS=0 MAX_PAR=1`)으로 띄웠고, 0/4/5 확대는 [NEEDS-HUMAN]으로 올렸다.
- 사람이 승인하면 체인을 멈추고, 아직 제출되지 않은 spec만 넘겨 기본값(0 4 5, 3개)으로 다시 띄운다. 진행 중인 run은 ckpt에서 재개하므로 잃는 것이 없다.
