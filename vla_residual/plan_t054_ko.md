# T054 GRPO mix-hold — plan (제출 전)

- 브랜치는 `exp/grpo-mix-hold`다. `origin/exp/dist-progress`(1885535)에서 분기했다.
- worktree는 `/workspace/StochRL/.claude/worktrees/grpo-mix-hold`다.
- 질문: 학습과 평가의 MDP 불일치(첫 성공에서 종료 vs 16 결정 완주)를 없애되 once 신호를 남기면, GRPO가 end를 지키면서 once도 유지하는가.
  - T029 GRPO-hold는 return ≡ end로 두었고 0.555/0.492로 학습이 안 됐다.

## 1. 구현

### 1a. T029에서 가져온 것과 방법
- `origin/exp/success-hold`(a89f2f0)는 `exp/vla-residual` 시점 코드다. 그 뒤 core.py가 크게 바뀌었으므로(T032–T052) cherry-pick하지 않았다. 두 기능을 손으로 이식했다.
  - **종료 해제**: train split에서 `term = 0`(T029의 `reward_mode != first_success` 분기와 같다). truncation은 `dec >= 16`일 때만이다. 학습 config는 E2처럼 `auto_reset=False`, rollout epoch당 16 결정이다. 그래서 모든 episode가 16 결정을 완주한다.
  - **성공 지속 집계**: h_t는 결정 t의 마지막 sim step의 success 플래그다(T029 `hold_reward`의 h_t와 같다). episode마다 Σh_t, h_T(= end), 잃은 횟수(h_{t−1} ∧ ¬h_t)를 센다(T029의 `n_lost`).
- once는 기존 `success_once`다(결정 안의 어느 sim step이든 성공). E2와 같은 정의다.

### 1b. 점수 (`vla_residual/core.py`, `env.train.vla_residual.score_mode`)
- `mix`: R = 0.5·1[once] + 0.5·1[end] + 0.5·(1/16)·Σ_t h_t
- `mix_cost`: R = mix − β·(1/16)·Σ_t ‖tanh u_t‖². u_t는 env가 받은 샘플 pre-tanh 행동이고, ‖·‖²는 7차원 합이다.
- env는 활성 episode의 truncation 결정(16번째)에서 R을 한 번 지급하고, 다른 결정은 0을 지급한다. 그래서 RLinf GRPO score(첫 done까지의 무할인 합)가 정확히 R이다.
  - mix 항은 모두 2진 분수라 float32에서 정확하다. 같은 결과의 그룹은 advantage가 정확히 0이다.
- 기본값 `score_mode: none`이면 새 경로(`self.mix=False`, `res_log=False`)를 타지 않는다.
  - yaml 기본값을 추가했다(`mix_beta: 0.0`, `res_log: False`).
  - T052의 `dprog` 조건을 `score_mode != "none"`에서 `== "dist_final"`로 좁혔다. none과 dist_final에서는 동작이 같다.
- 로그 전용 `res_log`(eval split에서 켬; mix에서는 자동으로 켜짐)를 추가했다. episode마다 결정을 pre/post로 나눈다.
  - pre: 결정 전 success_once가 거짓
  - post: 결정 전 success_once가 참
  - hold: 직전 경계에서 성공 중
  - 각 부분에 대해 residual z(mm/sim step = 1000·α_z·tanh u_z, α_z = 0.02 m)와 |z|, ‖tanh u‖, ‖tanh u‖²의 합과 개수를 기록한다.
  - train은 샘플된 u, held-out은 평균 u 기준이다.

### 1c. 그 외 E2와 같다
- t022_grpo config, 27 업데이트, 2×32 env×16 결정 = 업데이트당 1024 결정 slot, group 8이다.
- lr 1e-4, init_logstd −1.5, seed 0, held-out 128 평가(9 업데이트마다)도 같다.
- 실행: `vla_residual/run_t054.sh <mix|mix_cost> 0`.
- env step(smoke로 측정):
  - mix는 업데이트당 5120 step으로 고정된다(64 episode × 80).
  - E2 t022-grpo-s0은 평균 4506이다(성공 종료 때문). 즉 +13.6%다.
  - 27 업데이트로 0.138M step이고, E2는 0.122M이다.

### 1d. GPU 규칙
- L1 수정(2026-12-01)에 따라 GPU는 {0, 2}만 쓴다.
- 가드는 세 곳에 있다.
  - `run_t054.sh`: CUDA 전에 CUDA_VISIBLE_DEVICES ∉ {0,2}이면 exit 3으로 끝내고, 체인이 `-rN`으로 재제출한다.
  - `run.sh`: `VR_GPUS`로 허용 목록을 받는다.
  - `repcritic/rc_common.py`: `VR_ALLOWED_GPUS`를 읽고, 없으면 `VR_GPUS`를 읽는다. 기본은 "0 1"이고, ≥3은 항상 거부한다. 원래 {0,1}이 하드코딩되어 GPU 2에서 SystemExit가 났다.
- 체인(`submit_t054.sh`)은 아래 네 조건이 모두 맞을 때만 제출한다.
  - (a) GPU 2 사용 메모리가 1000 MiB 미만이다.
  - (b) `t05[3-6]-*` STATUS 중 queued·running이 0개다.
  - (c) 가장 낮은 빈 GPU가 0 또는 2다.
  - (d) `gpu2.lock`을 잡은 검증·smoke가 없다.
- run은 순차로 돈다. mix가 끝난 뒤에야 mix_cost 제출을 시도한다. 외부 OOM이 나면 1회 재제출한다.
- 하네스 밖 검증과 smoke는 `gpu2_gate_t054.sh`로 돌렸다. `flock /outputs/StochRL/gpu2.lock`으로 감싸고, 여유 18 GB 이상과 (b)를 확인한 뒤 시작한다.

## 2. β 산정 (사전 등록, 고정): **β = 0.1573**
- init 정책은 B0 + 탐색 noise다.
  - `vr_init.zero_last=True`라서 모든 상태에서 평균 u = 0이다.
  - u는 상태와 무관하게 N(0, e^{−1.5}²) = N(0, 0.2231²)를 차원별로 따른다.
  - 따라서 init의 cost 항 기대값은 rollout 상태와 무관하다.
- Monte Carlo(4e7 draw): E[Σ_7 tanh(u)²] = 0.31795 (se 3e-5)이다. β = 0.05 / 0.31795 = 0.15726이고, 0.1573으로 반올림했다.
- 실제 rollout으로 확인했다.
  - env 검증(64 episode, 같은 noise 분포): cost 항 평균 0.0512
  - smoke 1 업데이트(64 episode, 실제 RLinf actor 샘플): 0.0503
  - 둘 다 목표 0.05와 맞다.
- init에서 episode 간 cost 항의 sd는 0.0061이다.
  - **주의(해석용)**: mix_cost에서는 mix 부분이 같은 그룹(all-fail 등)도 cost 차이 때문에 점수가 갈린다. 그룹 z-score가 이 작은 차이를 단위 크기 advantage로 키운다.
  - 그러면 그 그룹은 "residual 크기를 줄여라" 신호가 된다. smoke 1 업데이트에서 all_equal_score 0.0, all_equal_mix 0.375였다.
  - 사전 등록 식 그대로 돌리고, 진단에 `all_equal_mix_frac`를 따로 둔다.

## 3. 검증 (전부 통과) — `/outputs/StochRL/t054/val/`

### 3a. unit (CPU) — `unit.json`
- 실제 `ResidualVLAEnv._mix_update/_mix_score`를 합성 성공 시퀀스로 돌렸다.
  - 512 episode다. 회복·상실이 있고, 123 episode는 회복이 2번 이상이다. 결정 사이에만 성공한 once ≠ h 경우도 넣었다.
- RLinf `calculate_scores`를 닫힌 식과 비교했다.

| 검사 | mix | mix_cost |
|---|---|---|
| RLinf score vs 닫힌 식 | 최대 오차 **0.0**, 비트 일치 | 6.0e-8 |
| 16번째 전 비영 보상 / done | 0 / 0 | 0 / 0 |
| 같은 시퀀스 8개 그룹의 advantage | **정확히 0** | – |
| pre/post/hold 개수, z 합, nlost를 손 계산과 비교 | 일치 (z 오차 < 1e-5) | 일치 |

### 3b. env (GPU 2, 929 s) — `env.json`
- 실제 train-split env를 썼다. 32 env, group 8, rollout 2개(64 episode), 같은 seed와 같은 u다.
- 순서: O1 = E2 코드(`git show origin/exp/dist-progress:vla_residual/core.py`, 같은 scene과 π0.5 공유) → N1 새 코드 기본 → M mix → K mix_cost → N2 새 코드 기본 → O2 E2 코드.

| 검사 | 결과 |
|---|---|
| **기본 모드 vs E2** | eid 동일. obs 행 일치 O1–N1 0.778 = O1–O2 0.778(같은 E2 코드끼리), N2–O2 0.805, N1–N2 0.858. N 보상은 sparse {0,1}이다 |
| mix: term / truncation 위치 | term 0, truncation은 16번째 결정에만, 64개 모두 |
| mix: 16번째 전 비영 보상 | 0 |
| mix: RLinf score vs 닫힌 식(env의 결정별 success 플래그로 계산) | **0.0**, 비트 일치 |
| mix: train_episodes.jsonl score / dec | 오차 0.0, dec 모두 16 |
| mix_cost: RLinf score vs 닫힌 식(넣은 u로 계산) | 6.7e-8, 로그 9.2e-8 |
| auto-reset(`auto_reset=True`, 32 결정) | done은 결정 16과 32에만 있다. 모든 slot이 새 eid를 받고, reset 뒤 dec 0, final_info는 16·32에 있다. 두 번째 episode 보상은 32에만 있다 |
| 성공 뒤 동작(init noise) | once 0.219, end 0.094. 잃음 9회, 회복 15회 |

- 기본 모드 비트 동일의 근거는 셋이다.
  - (i) 기본값(`score_mode none`)에서 새 코드는 assert와 플래그 계산만 한다.
    - `self.mix=False`, `res_log=False`다.
    - `term` 식은 `ignore_terminations or False`라 같다. `dprog` 조건은 none에서 같다.
  - (ii) env 비교: 새 코드와 E2 코드의 일치율이 E2 코드끼리 일치율과 같은 수준이다(첫 run 효과는 T049·T052와 같은 숫자).
  - (iii) RLinf 쪽 코드는 바꾸지 않았다.

### 3c. smoke (GPU 2, 258 s) — `smoke_mix_cost/`, `smoke_mix_cost.log`
- mix_cost 1 업데이트(val·save 1), eval 32 episode, rc 0이다. t054_metrics가 동작했다.
- train: once 0.125, end 0.031, 점수 평균 0.047, cost 항 0.0503, env step 5120이다.
- held-out 32: 0.594/0.563이다. B0 rep0 기준 preservation once 0.79, end 0.74다.

## 4. 진단 (`t054_metrics.py` → `metrics.json["t054"]`)
- 업데이트별 항목:
  - train once·end·hold 비율
  - env step
  - 점수 평균, cost 항
  - `all_equal_score_frac`(GRPO advantage 0인 그룹 비율)
  - `all_equal_mix_frac`(mix 부분만)
  - `all_equal_once_frac`(E2 sparse 정의). E2 s0 기준은 평균 0.176, 처음 9개 0.194, 마지막 9개 0.125다.
  - `once8_end_split_frac`(8/8 once 그룹 중 end가 갈린 비율)
- residual: z(mm/step), |z|, ‖tanh u‖를 pre·post·hold로 나눠 기록한다. train과 held-out 모두다.
- held-out: 평가마다 once·end와 P(end 실패 | once 성공)를 기록한다.
  - 마지막 평가를 B0 rep0(T050, 같은 128 id, eval noise rep 0)와 짝지어 preservation·recovery once·end를 구한다(T051/T032 정의).
  - E2 s0 최종도 같은 방식으로 기록한다: 0.742/0.625, P(end 실패 | once) 0.158, preservation once 0.778, end 0.681.
  - 이 기준은 128 episode·rep0이다. T051의 256·2-rep 표와는 직접 비교하지 않는다.

## 5. 판정 (사전 등록)
- keep 후보: once ≥ 0.72 **그리고** end ≥ 0.66. 즉 end가 E2 s0 0.625보다 0.035 이상 높아야 한다.
- 그러면 L1이 seed와 0.29M 확인을 결정한다.
- 비교 대상: E2 s0 0.742/0.625, T029 GRPO-hold 0.555/0.492.

## 6. 예산 (상한 3.0 GPU-h)
- 하네스 밖 사용은 **0.44 GPU-h**다.
  - env 검증 실패 2회: 94 s(GPU 2가 외부 프로세스로 찼을 때 renderer buffer 실패), 294 s(dprog 버그)
  - env 검증 통과 929 s
  - smoke 258 s
- 예상 run당 시간:
  - E2 t022-grpo-s0은 1.25 GPU-h였다(학습 약 1.0, 평가 약 0.23).
  - env step +13.6%를 학습 부분에 반영하면 약 1.38이다.
- mix: 0.44 + 1.38 ≈ 1.82다.
- mix_cost: 체인이 mix의 실제 GPU-h를 추정치로 쓴다. used + est > 3.0이면 SKIP하고 `/outputs/StochRL/t054/SKIPPED`에 기록한다.
  - 지금 추정으로는 0.44 + 2×1.38 = 3.20 > 3.0이다. **mix가 1.28 GPU-h를 넘으면 mix_cost는 SKIP된다**(가능성이 높다). 명세의 "초과 예상 시 mixcost SKIP" 규칙을 따른다.

## 7. 제출
- `T054_PRE_GPUH=0.44 vla_residual/submit_t054.sh "t054-mix-s0:mix:0:1.4" "t054-mixcost-s0:mix_cost:0:1.4"`
- 로그는 `/outputs/StochRL/t054/chain.log`에 쓴다.
