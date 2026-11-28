# T043 — 결정 단위 특권 world model gradient 관문 (P0, CPU)

- 날짜: 2026-11-28
- 브랜치 `exp/wm-gate`(`origin/exp/qvgm-gate` 354609d에서 분기). 코드는 `wmgate/`.
- **사전 등록**: `wmgate/plan_t043_ko.md`. branch 결과에 점수를 대 보기 전에 커밋했다(f63fcf5).
- **GPU 0 GPU-h**(CPU만), 새 rollout 없음, 학습 run 없음.
  - CPU wall: T040-repro critic 10 run을 병렬로 약 42분, WM/V 75 model 약 3분, 평가 수 분.
- 원자료와 중간물은 `/workspace/stochrl_t043/`에 있다(states, branch, models, t040repro, logs).

## 0. 결론
1. **판정: No-Go.** 사전 등록 조건 3개가 모두 실패했다. 혼합형(GRPO + WM BPTT 보조항) P1은 권하지 않는다.
   - 조건 1 실패: ρ_WM − ρ_T040repro = **−0.083 [−0.187, +0.025]**. WM이 오히려 점추정으로 낮다.
   - 조건 2 실패: ρ_WM = **0.028 [−0.050, +0.108]**. 0과 구분되지 않는다.
   - 조건 3 실패: grasp 구간 1-결정 정규화 MSE는 WM − 선형 = **−0.009 [−0.022, +0.009]**다. persistence보다는 훨씬 낫지만 선형 기준선과 구분되지 않는다.
   - 결론: **결정 단위 특권 world model을 거친 r̂ + γV gradient도 우리 과제에서 개선 방향을 주지 못한다.**
2. **문제는 신호가 아니라 world model이다(참고 판정).**
   - 같은 r̂ + γV를 후보의 **실제 다음 상태**(oracle 1-step)로 계산하면 ρ = **0.165 [0.076, 0.257]**다. T031 큰 수정에서는 0.348이다.
   - oracle − WM = +0.138 [+0.040, +0.226]이다. 같은 보상·가치에 WM 예측을 넣으면 그 신호가 사라진다.
   - 그래서 "한 결정 단위 보상·가치 신호 자체가 약하다"는 참고 판정은 **해당하지 않는다**(사전 등록 기준: CI 하한 > 0이고 ρ ≥ 0.1).
   - 다만 oracle도 T040-repro critic(0.110)보다 확실히 낫지는 않다. 차이는 +0.055 [−0.065, +0.180]이다.
3. **WM gradient는 악용된다.** base에서 g 방향으로 정규화 RMS 0.02만 움직여도 예측 J가 +0.094 오른다(J 평균 0.48, 203 상태 전부 상승).
   - 같은 이동에서 앙상블 불일치는 1.02배밖에 늘지 않는다. 불일치로 막을 수 없는 hacking이다(T040 Q-ascent와 같은 양상).

## 1. 데이터 손실과 대응 (사전 등록 §0)
- 11-23 정리로 T026/T031 후보 chunk 파일과 T040 data/critic 예측이 삭제됐다. parquet 결과 라벨과 T017 원자료는 남아 있다.
- **복원**: 원 코드 규칙 그대로 base(로그 chunk)에서 결정적인 후보만 다시 만들었다.
  - T026 pert ±u/±v 2.5 cm, T031 T1 10 cm, T05 5 cm, yaw, grip_flip.
  - root 회전 R = diag(−1, −1, 1)는 env의 `initial_robot_pos q=[0,0,0,1]`에서 가져왔다.
  - **검증**: 복원한 명령 xy 이동과 parquet afterK gripper 변위(후보 − base, 같은 CRN rep)의 cos 중앙값은 0.999–1.000이다. 변위 중앙값은 T026 2.11 cm로 원 보고 2.1 cm와 같고, T05 4.17 cm, T1 8.32 cm다.
- **제외**: T026 VLA cand 1–7(π0.5 재샘플 필요), T031 E1(sim 내부 상태 필요), E3, u0_ind.
- **평가 집합**(합계 203 상태, 2297 비교 행):

| 데이터셋 | 상태 | 비교 행 | 후보 |
|---|---|---|---|
| T017 branch **test split**(main + ext) | 120 | 1800 | VLA 샘플 15 vs cand 0 |
| T026 복원 | 50 | 200 | pert 2.5 cm 4 |
| T031 복원 | 33 | 297 | T1 4, T05 2, yaw 2, grip_flip |

- T017 branch를 넣은 것은 T040에 없던 추가다. test split이라 WM, V, critic 어느 것도 학습에서 보지 않았다. continuation이 1–4개라서 Δ가 거칠다.
- **T040-repro**: `qvgm/critic.py`를 그대로 CPU에서 재학습했다. 5 fold × seed 2이고, branch MC는 복원 행(fold당 460–470 행)만 썼다.
  - 원 T040 ρ 0.081 [0.013, 0.143]은 상태·후보 집합이 달라 직접 비교하지 않는다. 같은 집합의 T040-repro는 0.110 [0.031, 0.189]로 같은 수준이다.

## 2. 상태 정의 (34 연속 + 5 이진), 행동
| 묶음 | 차원 | | 묶음 | 차원 |
|---|---|---|---|---|
| qpos(arm 6, finger 2) | 8 | | 접시 pos | 3 |
| gripper pos / quat | 3 / 4 | | 물체−접시 rel | 3 |
| 물체 pos / quat | 3 / 4 | | gripper→물체 rel | 3 |
| 물체 속도(step 유한차분) | 3 | | 이진: grasp, finger 접촉, 물체–접시 접촉, on_target, ever_grasped | 5 |

- 행동은 실행 chunk 5×7이다. π0.5 모델 정규화 공간으로 옮긴 35차원이고, affine 오차는 1.8e-7다.

## 3. 보상 r̂ (train으로만 설계) — `reward_params.json`
- r̂(s) = 0.05·(reach + lift + place + release) + 1.0·σ̃
  - reach = (1−g)·e^(−d_gc/5cm) + g
  - lift = g·clip((h − h_rest)/5cm)
  - place = g·e^(−d_xy/5cm)
  - release = 1[d_xy<τ]·(1−g)·(finger 개폐 / 0.037)
- σ̃(대체 성공) = d_xy < 4.56 cm ∧ 1.50 cm < h < 3.59 cm ∧ g < 0.5 ∧ |v| < 1.1 mm/step이다.
  - forward는 hard이고, backward는 sigmoid straight-through다.
  - 임계값은 train on_target 결정 2015개의 분위수로 정했다.
- 구조는 SuperMimic Lemon 문서(reaching / placement / release / 성공 보너스, ST 대체 성공)를 참고했다. 웹 문서만 읽었고 코드는 가져오지 않았다. 계수는 우리 것이다.
- 검증:
  - 대체 성공 vs on_target(val)의 precision은 0.997, recall은 0.80이다.
  - val 첫 성공까지 Σr̂의 성공 AUROC는 0.986, point-biserial은 0.75다. σ̃가 성공 술어의 기하 복사이므로 높게 나오는 것이 당연하다.

## 4. World model 오차 (test 75 ep, fold-0 앙상블 5) — `wm_eval.csv`
- 변형 선택은 val 1/2/4 평균 nmse로 했다: 1S 0.081, **AR4 0.072** → AR4.
- nmse는 train 상태 표준편차로 정규화한 연속 MSE다. 괄호 안은 물체 pos 오차(cm)다.

| h | 구간(n, h=1) | **WM AR4** | WM 1S | 선형 | persistence |
|---|---|---|---|---|---|
| 1 | 전체(1200) | **0.037** (0.88) | 0.055 (0.76) | 0.041 (1.49) | 0.288 (1.00) |
| 1 | approach(449) | 0.034 (0.78) | 0.028 (0.61) | 0.039 (1.55) | 0.366 (0.30) |
| 1 | **grasp 직전·직후**(277) | **0.083** (1.90) | 0.171 (1.82) | 0.092 (2.91) | 0.518 (3.74) |
| 1 | lost(127) | 0.036 | 0.032 | 0.037 | 0.279 |
| 1 | placed(346) | 0.006 | 0.005 | 0.005 | 0.004 |
| 2 | grasp | 0.182 (3.42) | 0.745 | 0.124 (4.17) | 0.636 |
| 4 | 전체 | 0.154 (2.82) | 0.491 | 0.100 (3.51) | 0.500 |
| 4 | grasp | 0.253 (4.66) | 1.140 | 0.127 (4.72) | 0.697 |

- grasp 구간 h=1 paired 차이:
  - WM − 선형 = −0.009 [−0.022, +0.009]
  - WM − persistence = −0.436 [−0.470, −0.400]
- grasp 정확도(h=1, grasp 구간)는 WM 0.86, 선형 0.78, persistence 0.64다. 물체 위치 오차는 WM 1.9 cm vs 선형 2.9 cm로 더 작다. 그러나 사전 등록 지표(정규화 MSE)에서는 선형과 구분되지 않는다.
- 2–4 결정에서 AR 학습은 1S의 누적 폭발(grasp 1.14)을 크게 줄인다. 그래도 선형보다 나쁘거나 비슷하다.
- 1-결정 물체 오차 1.9 cm(grasp 구간)는 결과를 가르는 수정 크기(T026 2.5 cm, T031 5–10 cm)와 같은 규모다.
- `transport` 구간은 사전 등록한 우선순위 규칙 때문에 1개만 남았다. grasp_now가 운반 중에도 자주 바뀌어 grasp 구간으로 흡수된다.

## 5. V_φ (T017 test, 첫 성공 전 795 결정, fold 25 모델 평균) — `v_eval.json`
| 예측기 | AUROC 전체 | AUROC 같은 결정 index |
|---|---|---|
| **V_φ(특권 상태)** | **0.890** | **0.766** |
| T023 VLA V̂ (Platt) | 0.900 | 0.805 |
| T040 V(z) | — | 0.735 |

- 특권 상태로 학습해도 VLA V̂보다 낫지 않다. T017 policy의 결과 잡음이 지배적이다.

## 6. Gradient 정렬 (핵심) — `grad_alignment.csv`
- ρ = Spearman(g·(a_c − a_base), Δ_c)다. CI는 상태 bootstrap 2000회이고, 모든 차이는 같은 bootstrap 표본에서 paired로 냈다.

| 집합 (상태/행) | **WM grad** | T040-repro critic | action-only | **oracle 1-step** | WM 유한차분 | T040 유한차분 |
|---|---|---|---|---|---|---|
| **합계** (203/2297) | **0.028 [−0.050, 0.108]** | 0.110 [0.031, 0.189] | 0.058 [−0.006, 0.122] | **0.165 [0.076, 0.257]** | 0.075 [−0.018, 0.167] | 0.149 [0.063, 0.235] |
| T017 test (120/1800) | 0.035 [−0.075, 0.144] | 0.111 [−0.002, 0.216] | 0.077 | 0.137 [0.020, 0.241] | 0.084 | 0.119 |
| T026 (50/200) | −0.023 [−0.130, 0.080] | 0.016 | −0.055 | 0.082 [−0.050, 0.216] | 0.038 | 0.042 |
| T031 (33/297) | 0.013 [−0.078, 0.121] | 0.132 [0.070, 0.198] | 0.023 | 0.293 [0.154, 0.429] | 0.006 | 0.141 |
| T031 큰 수정(T1, grip_flip) | 0.045 | 0.109 | 0.023 | **0.348 [0.156, 0.525]** | 0.057 | 0.047 |
| T031 작은 수정(T05, yaw) | −0.049 | 0.181 [0.082, 0.282] | 0.022 | 0.157 [−0.037, 0.346] | −0.092 | 0.110 |
| 합계, 결과 = end | −0.004 | 0.098 | 0.055 | 0.141 | 0.044 | 0.144 |

- **paired 차이(합계)**:
  - WM − T040 = **−0.083 [−0.187, +0.025]**
  - WM − action-only = −0.030 [−0.124, +0.068]
  - oracle − WM = **+0.138 [+0.040, +0.226]**
  - oracle − T040 = +0.055 [−0.065, +0.180]
- T031에서는 WM − T040 = −0.119 [−0.215, −0.017]로, WM이 확실히 나쁘다.
- **oracle 분해(탐색적)**: r̂만 쓰면 0.092 [0.014, 0.181], γV만 쓰면 0.165 [0.076, 0.254]다. 신호의 대부분은 실제 다음 상태의 **V**에서 온다. 특히 T031에서는 grasp가 유지되는지가 결정적이다.
- **world model support**: 최근접 train 행동까지의 정규화 RMS 중앙값은 다음과 같다.
  - T017 VLA 0.27, T026 pert 0.36, T05 0.72, grip_flip 0.75, yaw 0.99, T1 1.16
  - 큰 수정은 support 밖이다. 앙상블 불일치는 base 0.09에서 T1 0.20으로 늘어난다.
  - 그러나 support 안(T017 VLA 샘플)에서도 WM 정렬은 0.035로 0과 구분되지 않는다.
- WM 유한차분 ΔJ와 oracle ΔJ의 상관은 데이터셋별 0.57–0.79다. WM이 큰 흐름은 맞히지만, 결과를 가르는 잔차(grasp 유지 여부, cm 단위 위치)를 못 맞힌다.

### 같은 상태 후보 순위 (T040 정의, pairwise accuracy) — `ranking.csv`
| 집합 | WM J | oracle J | T040-repro Q | T040-repro Q(A) |
|---|---|---|---|---|
| 합계 (3409 쌍) | 0.509 [0.462, 0.558] | 0.594 [0.543, 0.647] | **0.621 [0.582, 0.664]** | 0.554 |
| T017 test (2745) | 0.505 | 0.574 | 0.605 [0.561, 0.653] | 0.539 |
| T031 (540) | 0.533 | 0.707 | 0.726 | 0.628 |

- WM J − T040 Q = −0.113 [−0.172, −0.056]이다.
- 부수 관찰: T040-repro critic은 T017 test의 **VLA vs VLA 쌍에서 0.605 [0.561, 0.653]**이다. T040의 T026 VLA 쌍 0.585(n.s.)보다 표본이 크고 CI가 0.5 위다. 이 집합은 critic 학습에 쓰이지 않았다.

## 7. World model 악용 점검 — `exploit.csv`
| step(정규화 RMS) | 예측 ΔJ 평균(중앙값) | ΔJ > 0 비율 | 불일치 base → step | 비율 |
|---|---|---|---|---|
| 0.02 | +0.094 (+0.069) | 1.00 | 0.093 → 0.095 | 1.02 |
| 0.05 | +0.190 (+0.143) | 0.99 | 0.093 → 0.106 | 1.15 |

- 실제 후보 쌍의 ΔJ 산포는 수 %다. 그런데 gradient 방향 0.02 step(xyz 약 1.8 cm/chunk)이 J를 0.48에서 0.57로 올린다.
- 앙상블 불일치는 거의 그대로다. 혼합형 보조항 λ·L_wm은 GRPO 신호를 덮어쓰는 악용 방향을 줄 가능성이 크다.

## 8. 판정 (사전 등록 §7)
| 조건 | 값 | 결과 |
|---|---|---|
| 1. ρ_WM − ρ_T040repro CI 하한 > 0 | −0.083 [−0.187, +0.025] | ✗ |
| 2. ρ_WM CI 하한 > 0 | 0.028 [−0.050, +0.108] | ✗ |
| 3. grasp h=1 WM − min(기준선) CI 상한 < 0 | −0.009 [−0.022, +0.009] (vs 선형) | ✗ |
| 참고: oracle ρ 약함? | 0.165 [0.076, 0.257] | 아님 → 병목은 WM |

**→ No-Go.** 결정 단위 특권 world model gradient도 우리 과제에서 개선 방향을 주지 못한다.

## 9. P1 권고
- **혼합형(GRPO + λ·L_wm) P1은 띄우지 않기를 권한다.** 근거는 네 가지다.
  1. WM gradient 정렬 0.03은 T040 critic(0.11)보다 낮고 0과 구분되지 않는다.
  2. support 안(VLA 샘플)에서도 0.035다.
  3. 0.02 step이 J를 +0.09 올리는데 불일치는 1.02배다. GRPO 신호를 악용 방향으로 끌 위험이 크다.
  4. 1-결정 예측 오차(grasp 구간 물체 1.9 cm)가 결과를 가르는 수정 크기와 같은 규모다.
- 남는 단서(실행하지 않음):
  - (a) oracle 1-step 0.165와 T031 큰 수정 0.35를 보면, **실제 다음 상태의 V**에는 신호가 있다. 이 신호는 gradient가 아니라 **실제 실행 뒤 상태로 후보를 평가**하는 쪽(예: 짧은 sim lookahead / branch 기반 선택, PBRS의 terminal V̂)에서 쓸 수 있다.
  - (b) WM을 쓰려면 grasp 유지·해제 예측(이진 전이)이 먼저 좋아져야 한다. 결정 단위가 아니라 step 단위 dynamics와 접촉 상태 모델이 필요해 보인다(SuperMimic은 step 단위 8-step 창이다).
  - (c) T040-repro critic의 T017 test VLA vs VLA 0.605는 "π0.5 후보 N개 중 Q̄ argmax"(T040 §6c)의 근거를 조금 강화한다. support 안 선택이라 hacking이 없다.

## 10. 사전 등록 이탈·주의
- T040 원 예측이 없어 T040-repro(복원 행만 MC 학습)와 비교했다. 원 T040과 상태·후보 집합이 다르다.
- WM 오차표는 fold-0 앙상블로 냈다. gradient 평가는 상태별 cross-fit fold 앙상블을 썼다(T017 test는 5 fold 평균).
- oracle 1-step은 부분 관측 대체다. T026은 물체 pos가 관측되지 않아 WM 예측을 유지했고, T031은 finger 접촉이 관측되지 않는다.
- r̂·V 분해(oracle_r, oracle_v)는 사전 등록 밖의 탐색 지표다.

## 11. 산출물·재실행
- `/outputs/StochRL/t043/` 파일:
  - `summary_ko.md`, `wm_eval.csv`, `grad_alignment.csv`
  - `ranking.csv`, `exploit.csv`, `support_by_kind.csv`
  - `v_eval.json`, `rhat_eval.json`, `wm_select.json`, `gate.json`, `align_rows.parquet`
- 재실행:
```
PY=/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python; export CUDA_VISIBLE_DEVICES=
$PY -m wmgate.data                       # states/branch/T040-repro 입력 (+ 복원 검증)
bash /workspace/stochrl_t043/run_t040repro.sh   # 10 CPU run, ~42 min
$PY -m wmgate.train --procs 30           # WM 1S/AR4 + V, 5 fold x 5 seed
$PY -m wmgate.eval_wm ; $PY -m wmgate.align
```
