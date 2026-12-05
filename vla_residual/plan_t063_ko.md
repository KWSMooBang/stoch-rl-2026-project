# T063 RoboTwin π0 residual — 관문 결과와 학습 제출

브랜치 `exp/robotwin-pi0`(`origin/exp/robotwin-ext`에서 분기).
코드는 `vla_residual/` 아래에 있다.
- `rt_core.py`: `RT_POLICY=pi0` 분기
- 실행: `t063_py.sh`, `t063_offharness.sh`, `t063_gate1.sh`, `t063_gate2.sh`, `run_t063.sh`, `submit_t063.sh`
- 분석: `t063_stats.py`, `t063_paired.py`
- 설정: `configs/t063_grpo.yaml`, `configs/env/vla_residual_robotwin_pi0.yaml`

## 1. base 체크포인트
- `RLinf/RLinf-Pi0-RoboTwin-SFT-adjust_bottle`(HF, 7.6 GB)을 받아 `/workspace/data0/t063/ckpt/`에 두었다. norm stats는 체크포인트 안의 `physical-intelligence/robotwin`에서 읽는다(로그로 확인).
- 모델 설정은 RLinf `robotwin_adjust_bottle_ppo_openpi.yaml` + `model/pi0.yaml`을 따른다.
  - `pi05: False`, config `pi0_aloha_robotwin`(adapt_to_pi False, delta action 변환)
  - Euler 4 step, max_token_len 48, discrete_state_input False(상태는 suffix의 연속 토큰)
  - horizon 50, 14차원, 3 카메라
- π0.5 경로는 바뀌지 않는다. `RT_POLICY` 기본값이 pi05다.

## 2. residual 이식 (T059 설계 그대로)
- 행동, clip, chunk 50 실행, 결정 4개, 보상, 성공 기록, instruction 수정, GRPO group(4 env × 2 epoch = 8), 4 env × 16 epoch, ckpt 3 업데이트마다, 9 업데이트마다 Ray 재시작: 모두 T059와 같다.
- **관측 = π0 VLM(PaliGemma Gemma-2B) 17층의 head 카메라 image token 256개 평균**(표준화, clip ±5) + qpos + base chunk 요약 + t/T. OBS_DIM은 2105로 같다.
  - **층 선택 근거**
    - 17층은 18개 PaliGemma 층의 마지막이다. π0에서 action expert는 모든 층의 prefix KV를 읽지만, 마지막 층 출력이 가장 많이 가공된 prefix 표현이다.
    - π0.5 이식(T058)과 같은 층이라 두 base의 비교에서 관측 설계가 변수가 되지 않는다.
    - π0 prefix는 [head 256 | 왼 wrist 256 | 오른 wrist 256 | prompt 48]이고 상태 토큰이 없다. 그래서 head slot(앞 256개)의 위치가 π0.5와 같다. 모든 호출에서 head slot이 전부 유효한지 assert로 확인한다.
  - 표준화 통계: DR rand, train seed 0–63 × 결정 4 = 256개(`feat_stats_rt_pi0_vlm17_head.npz`, T058과 같은 방법)
- **α = 0.1 × q90 규칙**(T058): clean held-out 64 episode × 4 결정 = 256 chunk에서 chunk 안 관절 변화폭(max−min)의 q90을 구하고, 두 팔 중 큰 값에 0.1을 곱했다. gripper는 0.5다.
  - 같은 스크립트(`t063_stats.py alpha`)를 T058 π0.5 통계에 돌리면 T058 α가 정확히 재현된다.
  - **π0 α = [0.08, 0.23, 0.22, 0.24, 0.05, 0.08, 0.5] × 양팔**(π0.5는 [0.08, 0.23, 0.21, 0.23, 0.04, 0.08, 0.5]) → `/outputs/StochRL/t063/base/alpha.json`
- log σ −1.5, 마지막 층 0 초기화, lr 1e-4, update_epoch 4, minibatch 64, 27 업데이트 × 64 episode, eval 9/18/27(held-out 128).

## 3. 관문 결과
| 항목 | 결과 |
|---|---|
| clean, held-out 앞 64 seed(직접 경로) | once 0.9375, end 0.9375 (60/64) |
| DR rand, train seed 0–63(직접 경로) | 0.672 / 0.672 |
| **base: DR rand, held-out 128, RLinf 경로**(`final_eval.py`, 4 env × 32, mb 4, eval noise rep 0) | **once 0.609 (78/128), end 0.609** |
| residual 0 = base(wrapper u=0 vs 직접, rand 16 seed, seed별) | once·end **16/16 일치** |
| RLinf 경로 base vs 직접 경로(같은 16 seed) | 16/16 일치 |
| GRPO group 동일성(8 env, 같은 seed, train seed 2개) | state·head·wrist 이미지·병 pose 차이 0, 지시문 같음 |
| 1 업데이트 GRPO smoke(실규모 train, eval 8) | rc 0, ckpt 1, 432 s, VRAM 최대 15.7 GB, train 성공 0.52, group 8/8이 seed 하나, eval 8/8 = base, log σ가 움직임 |

- base 0.609는 10–90% 범위 안이라 명세대로 [STAGE1] 보고 없이 학습을 진행한다.
- clean 0.9375는 RLinf 표의 76.56%보다 높다. 차이의 원인은 확인하지 않았다. 후보는 다음과 같다.
  - T058 수정: seed별 결정적 지시문을 쓰고 success latch를 없앴다.
  - seed 집합이 다르다(여기서는 held-out 앞 64개).
  - RLinf 평가 설정(denoise step 등)이 다를 수 있다.
  - π0.5에서도 같은 수정을 거친 clean이 0.859였다(RLinf 85.94%). 그래서 수정만으로 생긴 차이는 아닐 수 있다.
- DR에서 π0(0.609)는 π0.5(T059 base 0.492/0.469)보다 높고, end 하락이 없다(once = end).
- VRAM: π0 torch peak 6.8 GB/호출, eval 중 장치 최대 18.2 GB(T059 π0.5 18.9 GB).

## 4. 분산 분해 → `decomposition_ko.md`
- 요약: ε 효과 B−D 0.112 [0.051, 0.174](π0.5와 같은 크기). **π0 ξ만으로도 C−D 0.056 [0.013, 0.112]**다(π0.5 0.008). D = 0이고 결정성 검증은 32/32다.
- (a)는 부분적으로만 성립한다. 탐색 분산의 주 원천은 residual이지만, π0는 π0.5만큼 결정적이지 않다(ε가 없을 때 group 4/16개에서 결과가 섞인다).

## 5. 학습 제출
- `t063-pi0-grpo-s0`(GRPO, seed 0, 27 업데이트) — 체인 `submit_t063.sh`(`T063_ALLOWED="0 4 5" T063_MAX_ACTIVE=3`, 로그 `/outputs/StochRL/t063/chain.log`)
  - 제출 조건: 하네스가 줄 GPU(가장 낮은 빈 GPU)가 {0, 4, 5} 중 하나이고, t06x run이 3개 미만이고, 그 GPU의 lock이 비어 있을 때다.
  - T062 체인과 같은 submit lock(`/outputs/StochRL/t062/chain_submit.lock`)을 써서 두 체인이 같은 GPU에 동시에 내지 않는다.
  - GPU 1·2·3이 비어 있으면 하네스가 그쪽을 주므로 제출을 기다린다. 받은 GPU가 다르면 run이 CUDA 전에 exit 3으로 끝나고 `-rN`으로 다시 낸다.
  - 실패하면 `-rN`으로 다시 내고 마지막 ckpt에서 재개한다. 최대 5회이고, 새 ckpt 없이 연속 2회 실패하면 체인을 멈춘다.
- 분석: run이 끝나면 `python vla_residual/t063_paired.py --run_dir /outputs/StochRL/runs/t063-pi0-grpo-s0` → step 9/18/27의 once·end를 base(`base_rlinf/eval_episodes.jsonl`)와 seed별로 짝지어 차이, paired bootstrap 95% CI, 승/패, McNemar p를 낸다.

## 6. 예산 (상한 5.0 GPU-h)
- 하네스 밖(`offharness.log`): gate1 0.274(GPU 0) + gate2 0.351(base 128 + smoke, GPU 4) + 분해 0.785(GPU 5) = **1.41**
- 체인 상한 `/outputs/StochRL/t063/BUDGET` = 5.0 − 1.41 ≈ **3.60**. run 추정은 3.2이고, 재개 1회분 여유가 있다.
- 디스크: ckpt `/workspace/data0/t063/ckpt_runs`, Ray tmp `/workspace/data0/t063/r`

## 7. 제출 경로 변경 (2026-12-05 21:27)
- 하네스는 비어 있는 가장 낮은 GPU를 준다. GPU 3이 늘 비어 있어 체인이 GPU 4/5를 받을 수 없었다. 그래서 L1 지시와 사람 승인(GPU 4·5 허용, 3 금지)에 따라 체인을 멈추고, **하네스 밖 GPU 4에서 직접** 돌린다.
- 드라이버 `vla_residual/t063_offrun.sh`
  - 시도마다 `t063_offharness.sh`가 GPU 4 또는 5를 고르고, 시도 내내 그 GPU의 lock을 쥔다. run 본체는 `run_t063.sh`다.
  - 재시도는 최대 5회다. 새 ckpt 없이 연속 2회 실패하면 멈춘다.
  - 예산(`BUDGET` 3.60)을 넘으면 멈춘다.
  - `chain_submit.lock`은 GPU를 고르는 동안 120 s만 기다린다. T062 worker가 하네스 GPU를 기다리며 이 lock을 계속 쥐고 있어서다. 다른 작업과의 배제는 gpu lock이 맡는다.
- 기록 위치
  - `RUN_DIR=/outputs/StochRL/runs/t063-pi0-grpo-s0`: STATUS, git_sha, gpus, stdout.log, metrics.json
  - 시도별 GPU-h: `offharness.log`(tag `t063-pi0-grpo-s0-aN`)
  - 끝나면 `results.tsv`에 한 줄을 추가한다(env `offharness-gpuN`). 드라이버 로그는 `/outputs/StochRL/t063/offrun.log`다.
- 시작 21:29(GPU 4). 첫 업데이트가 정상으로 끝났고, 장치 최대 16.1 GB다.
