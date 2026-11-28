# T046 — residual 탐색 noise 축소 (계획 · 1단계 결과 · 검증)

사람 지시(2026-11-29): residual 탐색 noise를 줄여 E2보다 학습이 나아지는지 본다. E2와 다른 점은 **초기 log σ 하나**다(log σ는 계속 학습 파라미터다).

## 브랜치·코드
- 브랜치 `exp/explore-noise`(worktree `/workspace/StochRL/.claude/worktrees/explore-noise`)는 `exp/crn-grpo` 7b49a5d에서 분기했다. `train_crn`은 기본 False로 두므로 E2와 같은 코드 경로다.
- `rlinf_ext.py`: `actor.model.vr_init.init_logstd`가 차원별 list도 받는다(7개 값, independent std만 허용). scalar 경로는 그대로다.
- `rlinf_ext._log_logstd`(로그만, `VR_LOG_LOGSTD=1`일 때 켜짐): rollout 정책의 log σ가 바뀔 때마다(= 업데이트마다) `$RUN_DIR/logstd.jsonl`에 한 줄 쓴다. 학습 후 `t046_metrics.py`가 `metrics.json["t046"]`에 합치고, checkpoint(9/18/27)와 대조한다.
- `run_t046.sh noise <seed>` = `run.sh grpo <seed>` + `actor.model.vr_init.init_logstd=[-2.0 ×7]` + T045 로그 옵션(rollout 로그, save_interval 9). GPU 0이 아니면 REFUSE(exit 3)한다.
  - 학습 후 `t045_metrics`(학습 성공률, adv 0 그룹 비율, nsr8)와 `t046_metrics`(log σ 궤적)를 돌린다.
- 나머지(관측 2092, α, 보상, lr 1e-4, 27 업데이트 × 64 episode, eval seed 1000 held-out 128, seed)는 E2와 같다.

## 1단계: 탐색 폭 sweep (학습 없음, GPU 0, `t046_stage1.py`, `analyze_t046.py`)
- 학습 조건 A(ξ 독립 + residual noise on), μ=0이다. train split 상태 24개(T045와 같은 id, seed 45) × 그룹 8이다.
- 모든 조건이 같은 상태와 같은 표준정규 z 스트림을 쓴다(u = σ·z). 그래서 조건끼리 상태 단위로 paired다. bootstrap은 상태 단위 2000회다.
- 결과: `/outputs/StochRL/t046/stage1/sweep.json`. wall 1573 s.

| 조건 | log σ 팔/그리퍼 | 학습 중 성공률 | 그룹 안 s² | 정보 있는 그룹 비율 | all0/all1 |
|---|---|---|---|---|---|
| S15 (E2) | −1.5/−1.5 | 0.156 [0.09, 0.22] | 0.124 [0.08, 0.17] | 0.583 [0.38, 0.79] | 0.42/0 |
| S20 | −2.0/−2.0 | 0.250 [0.17, 0.34] | 0.161 [0.12, 0.20] | **0.792** [0.62, 0.96] | 0.21/0 |
| S25 | −2.5/−2.5 | 0.370 [0.27, 0.48] | 0.182 [0.14, 0.22] | **0.792** [0.62, 0.92] | 0.21/0 |
| G30 | −1.5/−3.0 | 0.182 [0.12, 0.24] | 0.142 [0.10, 0.18] | 0.708 [0.50, 0.88] | 0.29/0 |
| S20G30 | −2.0/−3.0 | 0.323 [0.22, 0.44] | 0.159 [0.12, 0.19] | **0.792** [0.62, 0.92] | 0.21/0 |

S15 대비 paired 차이(95% CI)

| 조건 | 성공률 | s² | 정보 있는 그룹 비율 |
|---|---|---|---|
| S20 | +0.094 [+0.031, +0.161] | +0.037 [+0.003, +0.075] | +0.208 [+0.082, +0.375] |
| S25 | +0.214 [+0.135, +0.302] | +0.059 [+0.013, +0.106] | +0.208 [+0.042, +0.417] |
| G30 | +0.026 [−0.042, +0.094] | +0.019 [−0.028, +0.067] | +0.125 [−0.083, +0.333] |
| S20G30 | +0.167 [+0.078, +0.260] | +0.036 [−0.007, +0.082] | +0.208 [+0.042, +0.417] |

### 해석
- noise를 줄이면 학습 중 성공률이 올라간다(0.16에서 S25 0.37). 성공률이 0.5 쪽으로 가므로 그룹 안 분산도 오히려 커진다. 전부 0인 그룹은 0.42에서 0.21로 준다.
- 그리퍼만 줄인 G30은 효과가 작고 CI가 0을 포함한다. 성공률을 깎는 건 주로 팔 6차원(위치·회전) noise다.
- 정보 있는 그룹 비율은 S20·S25·S20G30이 같다(0.792, 24 상태 중 19). S20보다 더 줄여도 이 지표는 더 오르지 않는다.

### 선택(사전 등록 규칙 적용)
- 정보 있는 그룹 비율 최고: S20·S25·S20G30(동률, 0.792).
- 5개 조건의 CI가 모두 최고 조건의 CI와 겹친다. 그래서 σ가 가장 큰 S15가 뽑힌다. 규칙에 따라 S15 대신 **S20(전 차원 −2.0)**을 쓴다.
- 동률 3개 중 σ가 가장 큰 쪽으로 골라도 S20이다. 해석이 갈리지 않는다.

## 검증
- `validate_t046.py`(CPU, `/outputs/StochRL/t046/val/init_logstd.json`)는 RLinf `get_model`(+rlinf_ext 패치)로 t022_grpo actor를 seed 0/1/2에서 만들어 비교한다.
  - V1: scalar −1.5 vs list [−1.5]×7 → 9개 tensor 모두 비트 동일. E2 경로는 바뀌지 않는다.
  - V2: scalar −1.5 vs [−2.0]×7 → actor_logstd 외 모두 비트 동일이고, actor_logstd = −2.0이다.
  - V3: 길이가 틀리면 assert가 난다.
  - 결과: **PASS**.
- 나머지 경로(env, 보상, advantage, eval)는 T045의 `train_crn=False` = E2 비트 동일 검증을 그대로 물려받는다. 코드 변경은 모델 초기화와 로그뿐이다.
- smoke(`/outputs/StochRL/t046/smoke/`, GPU 0, 575 s): `run_t046.sh noise 0` + 3 업데이트, val/save 2. 결과는 rc 0이다.
  - logstd.jsonl: version 0 = −2.0 ×7. 업데이트 1–3에서 −2.000 ± 0.003으로 움직이고, checkpoint 2·3과 값이 정확히 같다.
  - rollout 로그 6개, t045 지표(업데이트 1–3 학습 성공률 0.23/0.31/0.25, adv 0 비율 0.38/0.13/0.13, 업데이트 3 nsr8 1.1)가 계산됐다. metrics.json["t046"]도 쓰였다.

## 추가 기록
- `metrics.json["t045"].per_update`: 학습 중 성공률, adv 0 그룹 비율, nsr8(T045 정의, 업데이트 10–27).
- `metrics.json["t046"]`: 업데이트별 log σ 궤적(7차원)과 checkpoint 대조값.

## 제출·판정
- 체인 `vla_residual/chain_t046.sh`: GPU 0 전용, 한 번에 1개, 다른 GPU에 배정되면 REFUSE 후 `-rN`으로 다시 제출한다.
  1. `t046-noise-s0`
  2. `/outputs/StochRL/t046/GO`가 생기면 `t046-noise-s1`, `t046-noise-s2`. `STOP`이면 종료한다.
- keep 기준(L1): once ≥ 0.72 그리고 end ≥ 0.60.
- 최종 비교: E2 평균 0.752/0.662(aulc, seed 분산 포함).

## 예산 (상한 5.0 GPU-h, 사람 승인)

| 항목 | GPU-h |
|---|---|
| 1단계 sweep(5 조건 × 24 상태, 1573 s) | 0.44 |
| 검증(CPU) | 0 |
| smoke(575 s) | 0.16 |
| **사전 사용 합계** | **0.60** |
| run 3개 × 약 1.3 | 3.9 |
| **예상 총합** | **4.5** |

- 체인 예산 가드: results.tsv의 t046-* gpu_h + 0.60 + 1.3이 5.0을 넘으면 그 run을 SKIP한다.
