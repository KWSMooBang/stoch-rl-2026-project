# T052 거리 진척 보상 — plan (제출 전)

브랜치 `exp/dist-progress`(`origin/exp/maxv-score` 35b8d77에서 분기), 커밋 64ab416. worktree `/workspace/StochRL/.claude/worktrees/dist-progress`.
질문: shaping 계열(T024/T028 PBRS, T048/T049 GRPO 점수)이 실패한 이유가 V̂ 부정확인가, shaping 자체인가. 정답 기하 거리로 같은 두 경로를 다시 돌린다. actor 입력은 E2/T022와 같다(거리는 보상 계산에만 쓴다).

## 1. 진척도 구현 (`vla_residual/core.py` `dist_progress`)
p(s) = [(1 − tanh(10·d_tcp)) + g + g·(1 − tanh(10·d_xy))] / 3 ∈ [0, 1) — 사전 등록 식 그대로.

| 항 | 읽는 곳 (env `PutOnPlateInScene25MainV3`, `inner.env.unwrapped`) | 단위 |
|---|---|---|
| carrot 위치 | `objs_carrot[carrot_names[select_carrot_ids]].pose.p` (evaluate()와 같은 선택) | m, world |
| plate 위치 | `objs_plate[plate_names[select_plate_ids]].pose.p` | m, world |
| TCP | `agent.robot.links_map["ee_gripper_link"].pose.p` | m, world |
| g | `agent.is_grasping(선택된 carrot)` 현재 값(evaluate()의 step별 `is_src_obj_grasped`; episode OR인 `episode_stats`가 아님) | bool |

- TCP: WidowX(`WidowX250SBridgeDatasetFlatTable`)에는 Panda의 `agent.tcp`가 없다. 팔 컨트롤러의 `ee_link`(= `ee_gripper_link`)를 TCP로 쓴다. 두 손가락 중점과의 거리는 2.76 cm로 일정하다(1088 상태, p10–p90 2.757–2.773 cm).
- 결정(chunk) 경계에서 계산한다: reset 직후 1개 + 매 결정의 K=5 sim step 뒤 16개(auto-reset 전). 읽기만 하고 sim을 진행시키지 않는다.
- 같은 group(같은 episode id)의 초기 p는 최대 3e-6만 다르다.
- 추가 로그(학습에 영향 없음): episode마다 p0, pT, pmax, pmean, gT, xyT(evaluate()의 xy_flag), gever, dxyT, dtcpT. 대상은 `train_episodes.jsonl`과 `eval_episodes.jsonl`(`dist_log=True`)이다.

### 사용 1 — GRPO 거리 점수 (`env.train.vla_residual.score_mode=dist_final`)
- R = 1(성공, 첫 성공에서 종료하는 규칙 유지), 실패는 0.5·p(s_T). s_T는 16번째 결정 뒤 상태다.
- env는 활성 episode의 truncation 결정에서 0.5·p(s_T)를 한 번 지급한다. 성공 episode에는 sparse 1만 있다.
- RLinf score(첫 done까지의 무할인 합)는 0이 아닌 항 하나의 합이므로 float32로도 정확하다. 성공은 정확히 1.0이다.
- `score_mode` 기본값 `none`이면 `self.dprog=False`이고, 새 코드는 실행되지 않는다(키 읽기와 assert만 한다).
- 기본값은 `configs/env/vla_residual_putonplate.yaml`에 선언했다(`score_mode: none`, `dist_log: False`; hydra struct 때문에 필요).

### 사용 2 — PPO 거리 PBRS (`+env.train.vla_residual.pbrs.potential=dist`)
- T024 PBRS 경로(`ResidualVLAEnv._shape`, `potential.shaped_reward`)는 분기 원점의 조상 커밋 ce11760에 이미 있다. 따라서 cherry-pick·port 없이 재사용하고, `potential()`만 `dist`일 때 `dist_progress(...)["p"]`를 돌려주게 했다.
- r′ = r + β(γΦ(s′) − Φ(s)), β = 1.0, γ = 0.96(T024와 같고 = algorithm.gamma).
- 성공 종료 시 Φ_T = 1(phi_term=1.0)이다. truncation은 Φ(s′)를 유지하고, done 뒤 tail step은 shaping 0이다(T024와 같다).
- β=0이면 `_shape`가 sparse reward 객체를 그대로 돌려준다.

### 그 외 동일
관측, α, lr, 탐색(init_logstd −1.5), rollout(2×32 env × 16 결정), 27 업데이트(≈0.12M env step), 평가(held-out 128, 9 업데이트마다), seed 규칙(actor.seed = env.train.seed = 0)은 모두 t022_grpo / t022_ppo config 그대로다. GRPO에는 T049처럼 `log_rollouts`와 `save_interval=9`(로그 전용)를 둔다. 둘 다 eval `dist_log=True`(로그 전용)다. 실행: `vla_residual/run_t052.sh <grpo|ppo> 0`.

T050에서 `final_eval.py`(평가 전용 entry)와 `run.sh`의 `VR_ENTRY`/`VR_TMP_SUFFIX`/`VR_SKIP_METRICS`를 가져왔다(기본 경로 동작은 같다).

## 2. 학습 전 검증 (전부 통과)
### 2a. env 검사 — `/outputs/StochRL/t052/val/env.json` (`validate_t052.py`, GPU 1, 674 s)
- 조건: train split, 32 env, group 8, rollout 2개(64 episode). seed와 u를 같게 두고 A off → B dist_final → C off → D PBRS β1 → E PBRS β0 순서로 돌렸다.

| 검사 | 결과 |
|---|---|
| 손 계산 p vs 코드. 손 계산은 다른 접근 경로를 쓴다: evaluate()의 extra_stats carrot·plate 위치, 컨트롤러 `ee_pose`, env별 python 루프 `is_grasping`. 대상은 17 상태 × 64 | 최대 오차 9.0e-8 |
| 손 계산 vs env tracker(활성 상태) | 9.0e-8 |
| p 범위 | [1.6e-12, 0.890], < 1 |
| RLinf `calculate_scores` vs 닫힌 식(1 / 0.5·p_hand(s_T)) | 최대 오차 2.6e-8 |
| 성공 score == 1.0 정확히 / 실패 < 0.5 | 예 / 예 |
| 보상 − sparse == 실패 truncation step의 0.5·p 뿐 | 오차 3.0e-8 |
| train_episodes.jsonl score == 닫힌 식 | 예 (64행) |
| A(off) 보상 == sparse {0,1} / E(β0) 보상 == sparse | 예 / 예 |
| PPO D 보상 == sparse + (0.96·Φ′ − Φ), Φ는 손 계산, Φ′=1(성공 종료) | 최대 오차 1.5e-7, tail 0 |
| zero-adv group 비율: sparse vs 거리 점수 | 0.125 → 0.0 |

- 궤적 일치율(obs 행): A–B 0.778, B–C 0.973, A–C 0.778, D–E 0.859.
  - 첫 run(A)이 나머지와 다른 것은 off–off(A–C)에서도 같다(T049 검증과 같은 숫자).
  - 이것은 run 간 PhysX/π0.5 비결정성이고, 새 코드 때문이 아니다. term·trunc 일치는 0.999–1.0이다.
- 기본 모드 "비트 동일"의 근거는 셋이다.
  - (i) 기본값에서 새 코드 경로를 타지 않는다.
  - (ii) 보상이 정확히 sparse다.
  - (iii) 2c의 B0 평가는 `dist_log`를 켰는데도 T050 B0 rep0와 정확히 같다(0.5625/0.5390625).

### 2b. PPO shaping 크기 (D, 학습 탐색 잡음 rollout 64 episode, 성공 14)
| 양 | 값 |
|---|---|
| sparse 성공 보상 | 1.0 |
| 성공 step shaped 보상 r′ | 중앙값 1.22 (IQR 1.19–1.29, 최대 1.69) |
| 성공 직전 Φ(s) | 중앙값 0.74 |
| 비종료 step ΔΦ | 평균 +0.011, \|ΔΦ\| 중앙값 0.034, p75 0.077, 최대 0.56 |
| episode shaping 합: 성공 / 실패 | 0.82 / −0.045 (중앙값) |
- 성공 종료의 Φ_T=1 덕분에 성공 보상은 상쇄되지 않고 1.2배 정도로 커진다(T024 교훈 반영). 실패 episode 합은 거의 0이다.
- smoke 1 업데이트: episode당 |shaping| 합 0.89, 성공 step 평균 r′ 1.27.

### 2c. 점수 분리도 — `/outputs/StochRL/t052/sep/separation.json` (held-out 128, eval 잡음 rep 0, 16 결정, 종료 없음)
| | B0 (once 0.5625) | t022-grpo-s0 (once 0.750) | 학습 rollout(2a B, once 0.22) |
|---|---|---|---|
| 실패 수 | 56 | 32 | 50 |
| 실패 p(s_T) 중앙값 [IQR] | 0.068 [0.042–0.114] | 0.061 [0.041–0.093] | 0.056 [0.024–0.109] |
| **실패 점수 0.5·p(s_T) 중앙값 [IQR]** | **0.034 [0.021–0.057]**, 최대 0.34 | **0.030 [0.020–0.046]**, 최대 0.11 | 0.028 [0.012–0.054], 최대 0.33 |
| 실패 max_t p 중앙값 [p75] | 0.211 [0.229] | 0.230 [0.636] | 0.200 [0.232] |
| 성공 max_t p 중앙값 | 0.838 | 0.825 | 0.765 |

- T049의 V̂ 실패 점수(중앙값 0.79, 성공 1과 차이 0.21)와 반대다. 실패 점수가 0 근처에 모이고 성공과의 차이는 약 0.97이다. 실패는 항상 0.5 미만이라 성공보다 낮다.
- 실패 범주와 p(s_T) 중앙값은 아래와 같다. 범주 중앙값은 진척 순서대로 증가한다.

| 실패 범주 | B0 | t022 |
|---|---|---|
| 잡은 적 없음 | 51개, 0.062 | 22개, 0.061 |
| 잡았다 놓침 | 4개, 0.127 | 10개, 0.065 |
| s_T에 잡고 접시 밖 | 1개, 0.68 | 0개 |
| s_T에 잡고 접시 위 | 0개 | 0개 |

- **주의(사전 등록 식의 성질)**
  - 실패의 대부분은 s_T에 잡고 있지 않다(g=0). 그러면 p = (1 − tanh 10 d_tcp)/3이다.
  - 실패끼리의 순위는 "마지막 상태에서 gripper가 carrot에 얼마나 가까운가"와 정확히 같다(Spearman(p_T, −d_tcp) = 1.0).
  - 중간에 잡았다 놓친 진척(t022 실패 max_t p의 p75 0.64)은 p(s_T)에 거의 반영되지 않는다.
  - 실패 점수 범위가 0–0.1로 좁아도 group z-score 뒤에는 all-fail group의 advantage 크기가 sparse 0에서 O(1)로 바뀐다. 이 신호가 "끝에 carrot 근처에 머물기"를 강화할 수 있다. 학습 중 진단으로 본다.
- 접시 위에서 잡고만 있는 상태는 init에서 0이다(B0 end-실패 중 1.7%, t022 0%).

### 2d. smoke (1 업데이트, eval 32, GPU 1) — 둘 다 rc 0
- GRPO: score 평균 0.17, zero-adv 0.0 (sparse 기준 0.375), 실패 점수 중앙값 0.034. metrics.json["t052"] 생성.
- PPO: 위 2b 값. metrics.json["t052"] 생성.

## 3. runs와 GPU
| run_id | 내용 | 추정 |
|---|---|---|
| `t052-dist-grpo-s0` | E2 + score_mode=dist_final, seed 0 | 1.3 GPU-h |
| `t052-dist-ppo-s0` | T022 PPO + PBRS(Φ=p, β1, γ0.96, Φ_T=1), seed 0 | 1.3 GPU-h |

- GRPO를 먼저 제출한다. `vla_residual/submit_t052.sh`는 아래 조건이 모두 맞을 때만 제출한다.
  - (a) harness가 고를 가장 낮은 빈 GPU 번호가 0 또는 1이다.
  - (b) GPU 0·1 중 빈 GPU 수가 실행 중인 t052 run 수보다 크다. 학습과 평가 사이에 메모리가 잠깐 비는 것을 빈 GPU로 오인하지 않기 위해서다.
  - (c) queued인 t052 run이 없다.
- `run_t052.sh`는 CUDA 전에 0·1이 아닌 GPU를 거부한다(exit 3). 거부되면 `-rN`으로 재제출한다.
- 지금 GPU 0은 외부 프로세스가 약 23 GB를 쓰고 있다. 따라서 GRPO는 GPU 1에서 돌고, PPO는 GRPO가 끝난 뒤(또는 GPU 0이 비면) 제출된다.
- 해킹 진단(학습 중 기록, metrics.json["t052"]): 업데이트별 실패 중 (gT ∧ xyT) 비율("접시 위에서 잡고만 있기"), p(s_T) 평균 추이(전체·실패), 실패 점수 중앙값·IQR, zero-adv 비율(GRPO), PPO shaping 합과 |shaping|. held-out 평가에도 같은 항목을 기록한다.

## 4. 예산 (상한 3.2 GPU-h, BUDGET-CHECK 없음)
| 항목 | GPU-h |
|---|---|
| env 검증 676 s + 실패한 hydra 시도 23 s + 분리도 평가 627 s + smoke 510 s | **0.51** (사용) |
| t052-dist-grpo-s0 (T049 실측 1.22) | 1.3 (추정) |
| t052-dist-ppo-s0 (T022 PPO 실측 1.29, T024 1.27) | 1.3 (추정) |
| 합 | 3.11 |

chain은 PPO 제출 직전에 `used + running×1.3 + 1.3 > 3.2`이면 PPO를 SKIP한다(`/outputs/StochRL/t052/SKIPPED`).
