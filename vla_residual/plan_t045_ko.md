# T045 — CRN-GRPO (계획 · 1단계 결과 · 검증)

사람 지시(2026-11-28): 같은 GRPO 그룹 8 env가 π0.5 flow noise ξ를 공유하게 한다(common random numbers). E2와 다른 점은 이것 하나다.

## 브랜치·코드
- 브랜치 `exp/crn-grpo`(worktree `/workspace/StochRL/.claude/worktrees/crn-grpo`)는 `exp/residual-input` 0b2d9ca(E2 = t022-grpo-s0, t030-grpo-s1/s2와 같은 코드 경로)에서 분기했다.
- 플래그 `vla_residual.train_crn`(기본 False, train split에서만 켜진다)
  - `core.py` `_noise()`의 학습 분기를 바꾼다. 켜면 slot i의 ξ를 `crn_seed(env seed, train rollout 번호, 그룹 i//8, 결정 번호)`로 seed한 generator에서 뽑는다.
    - 같은 그룹 8 env는 같은 ξ를 받는다.
    - 그룹, 결정, rollout epoch(= full train reset 1회)가 다르면 ξ도 다르다.
  - 끄면 기존 코드대로 `torch.randn(..., generator=self.gen)`을 쓴다.
  - eval 분기((episode id, 결정, rep) seed)는 바꾸지 않았다.
- 로그용 추가 기능. 학습 동작은 바꾸지 않으며 검증으로 확인했다.
  - `vla_residual.log_rollouts=True`: rollout epoch마다 `$RUN_DIR/rollouts/rNNNN.npz`에 obs, u, 결과, done 결정을 저장한다.
  - `runner.save_interval=9`(E2는 27): global_step 9, 18에서도 actor weight를 저장한다. gradient 통계 계산용이다.
    - RLinf는 `save_interval`이 `val_check_interval`(9)로 나누어떨어져야 한다(assert). 그래서 업데이트마다 저장할 수 없다.
    - eval 주기를 바꾸면 E2와 달라지므로 바꾸지 않았다.
- run 도구
  - `vla_residual/run_t045.sh crn <seed>` = `run.sh grpo <seed>` + `env.train.vla_residual.train_crn=True` + 위 로그 옵션 2개. GPU 0이 아니면 REFUSE(exit 3)한다. assets는 `ln -sfn /workspace/stochrl_t042/maniskill_assets`로 연결한다.
  - 나머지(관측 2092, α, 보상, lr 1e-4, 27 업데이트 × 64 episode, eval seed 1000 held-out 128, seed)는 E2와 같다.
  - 학습 후 `t045_metrics.py`가 `metrics.json["t045"]`에 업데이트별 지표를 쓴다.

## 1단계: 분산 분해 사전 측정 (학습 없음, GPU 0, `vla_residual/t045_stage1.py`, `analyze_t045.py`)
- 상태: train split episode id(held-out 128·excluded와 겹치지 않음, seed 45). 한 상태 = 8 env 그룹이다. 결과는 success_once(GRPO 보상)다.
- 정책
  - init: μ=0, log σ=−1.5. 학습 시작 정책이다. 24 상태.
  - e2: t022-grpo-s0 global_step_27, log σ≈−1.51. 예산 때문에 16 상태로 줄였다.
- 조건
  - A: ξ 독립 + ε on(= E2 학습)
  - B: ξ 공유 + ε on(= CRN 학습)
  - C: ξ 독립 + ε off(u=μ)
  - D: ξ 공유 + ε off
- 모든 조건이 같은 상태 id를 쓰므로 bootstrap은 상태 단위 paired 2000회다.
- 결과: `/outputs/StochRL/t045/stage1/decomposition.json`, `gradstats.json`

### 그룹 안 결과 분산 s²(8개 결과의 불편 분산, 상태 평균)

| 정책 | 조건 | s² [95% CI] | 성공률 | adv 0 그룹(all0/all1) | s²/p̄(1−p̄) |
|---|---|---|---|---|---|
| init | A ξ독립+ε | 0.124 [0.079, 0.172] | 0.156 | 0.42 (0.42/0) | 0.94 |
| init | B ξ공유+ε | 0.110 [0.077, 0.142] | 0.125 | 0.29 (0.29/0) | 1.00 |
| init | C ξ독립 | 0.156 [0.115, 0.197] | 0.479 | 0.25 (0.17/0.08) | 0.63 |
| init | D ξ공유 | 0.014 [0.000, 0.037] | 0.443 | 0.92 (0.54/0.38) | 0.06 |
| e2 | A | 0.136 [0.095, 0.175] | 0.219 | 0.19 (0.19/0) | 0.80 |
| e2 | B | 0.161 [0.107, 0.213] | 0.297 | 0.25 (0.25/0) | 0.77 |
| e2 | C | 0.180 [0.125, 0.230] | 0.523 | 0.25 (0.19/0.06) | 0.72 |
| e2 | D | 0.029 [0.000, 0.064] | 0.531 | 0.81 (0.31/0.50) | 0.12 |

### 분해(paired 차이, 95% CI)

| 성분 | init | e2 |
|---|---|---|
| base 운 (A−B), 학습 조건 | +0.013 [−0.028, +0.060] | −0.025 [−0.069, +0.020] |
| residual 탐색 (B−D) | +0.096 [+0.057, +0.134] | +0.132 [+0.064, +0.193] |
| 물리·렌더 잡음 (D) | +0.014 [0.000, +0.037] | +0.029 [0.000, +0.064] |
| base 운, ε 없을 때 (C−D) | +0.142 [+0.100, +0.183] | +0.151 [+0.100, +0.200] |
| adv 0 비율 변화 (B−A) | −0.13 [−0.33, +0.08] | +0.06 [−0.13, +0.25] |

### GRPO gradient 분산 (`t045_gradstats.py`, 같은 정책·같은 상태, A vs B)
- 정의(run 지표와 같다)
  - 그룹 g의 gradient: `g_g = (1/8) Σ_i Â_i (1/L_i) Σ_{t<L_i} ∇θ log π(u_it|o_it)`. RLinf GRPO의 ratio 1 gradient와 같고, episode 가중은 masked_mean_ratio를 따른다.
  - `tr_cov`는 그룹 사이 trace 분산이다.
  - `nsr8 = (tr_cov/8) / (|E ĝ|² + tr_cov/8)`: 학습 업데이트 1회(8 그룹)의 gradient에서 noise가 차지하는 비율이다. 1에 가까울수록 신호가 없다.
- 결과

| 정책 | A nsr8 | B nsr8 | A−B [95% CI] | 그룹 gradient 쌍 cos (A/B) |
|---|---|---|---|---|
| init (24 그룹) | 0.92 | 1.01 | [−0.28, +0.19] | 0.013 / 0.002 |
| e2 (16 그룹) | 0.88 | 0.95 | [−0.25, +0.13] | 0.026 / 0.007 |

### 1단계 해석
1. **학습 조건(ε on)에서는 base 운이 그룹 안 분산의 주성분이 아니다.** A−B는 두 정책 모두 0과 구별되지 않는다. 주성분은 residual 탐색 잡음 ε(B−D)이다.
   - base 운은 ε가 꺼져 있을 때만 크다(C−D ≈ 0.14–0.15, 그 경우 전체 분산의 대부분).
   - ε가 켜지면 성공률이 0.45–0.53에서 0.13–0.30으로 떨어진다(T035와 같은 현상).
   - 이때 그룹 안 분산이 Bernoulli 상한 p̄(1−p̄)에 거의 닿는다(s²/p̄(1−p̄) = 0.8–1.0). 그래서 ξ를 고정해도 줄일 여지가 없다.
   - T017 ICC 0.21과 T026 일치 0.90은 ε 없는 조건(C/D에 해당)의 숫자다.
2. **CRN은 adv 0 비율과 gradient 잡음 비율을 의미 있게 바꾸지 않는다**(CI가 모두 0을 포함). 점추정으로는 B의 nsr8이 약간 높다. 업데이트당 gradient의 88–100%가 잡음이라는 점은 A, B 모두 같다.
3. 따라서 사전 예측은 "CRN의 학습 효과가 작거나 없다"이다. 2단계는 사람 지시대로 결과와 상관없이 진행한다.
- 주의
  - 상태 수가 24/16이라 CI가 넓다.
  - e2 정책은 학습 후 정책이므로 ε 크기는 init과 같지만 μ≠0이다.

## 2단계 검증 (`/outputs/StochRL/t045/val/`, GPU 0, `validate_t045.py`, `t045_val.sh`)

| 항목 | 결과 |
|---|---|
| ξ 그룹 안 비트 동일(2 rollout × 16 결정 × 4 그룹) | 통과 |
| ξ 그룹·결정·rollout 사이 서로 다름 | 128/128 고유 |
| 그룹 = 같은 eid | 통과 |
| rollout 로그 2개, shape, done_dec, eid 일치 | 통과 |
| `train_crn=False` vs E2 코드(0b2d9ca), 같은 seed, 2 reset × 5 결정 | eid·ξ·base chunk 모두 비트 동일 (E2 vs E2 반복도 비트 동일) |
| **결정 0 base chunk 그룹 안 비트 동일** | **불일치**. 그룹 안 max diff 0.001–0.019 (chunk |값| 중앙값 0.0067) |

- 결정 0 불일치의 원인(`chunk0.json`)
  - slot 0의 obs를 32 slot에 복제하고 같은 ξ를 주면 chunk가 비트 동일하다. batch 위치나 bf16 micro-batch 효과는 없다. 같은 입력으로 다시 돌려도 비트 동일하다.
  - 같은 eid 그룹 안 qpos(states)는 완전히 같다.
  - 렌더링 이미지는 slot마다 다르다(그룹 안 pixel max diff 150–203).
  - 결론: 남은 차이는 ManiSkill 렌더러가 env slot별로 내는 이미지 차이에서 온다. E2에도 똑같이 있다(T044 메모: 같은 eid 그룹도 비트 동일하지 않음). ξ 공유는 비트 단위로 성립한다. 1단계 D 조건의 s²(0.014–0.029)가 이 잔여 잡음과 물리 잡음을 함께 잰 값이다.
- smoke (`/outputs/StochRL/t045/smoke/`, GPU 0, 575 s): `run_t045.sh crn 0` + 3 업데이트, val/save 2, eval 32. 결과는 rc 0이다.
  - env worker에서 `train_crn=True` 로그가 찍혔다.
  - rollout 로그 6개, checkpoint 2·3이 저장됐다.
  - 업데이트 3의 gradient 통계가 계산됐다(nsr8 1.10, 업데이트 1–3 adv 0 비율 0.63 / 0.25 / 0.00).
  - eval 32는 0.719/0.656이다.
  - 첫 두 smoke는 설정 문제(config struct 키 미선언, save_interval assert)로 실패했다. 두 문제 모두 고쳤다.

## 추가 기록 (metrics.json["t045"])
- `per_update`: 학습 성공률(success_once), adv 0 그룹 비율(8 그룹), nsr8(all / head), tr_cov, |ĝ|².
  - gradient 통계는 그 업데이트 이전에 마지막으로 저장된 weight에서 계산한다. 업데이트 10–18은 global_step_9, 19–27은 global_step_18이고, 최대 8 업데이트 묵은 weight다.
  - 업데이트 1–9는 비운다.
- `e2_reference`: t022-grpo-s0, t030-grpo-s1, t030-grpo-s2의 train_episodes.jsonl에서 다시 계산한 adv 0 비율과 학습 성공률이다(평균 0.176 / 0.176 / 0.218, 사전 확인).
- E2 run의 gradient 분산은 로그(obs·u 미저장)로 다시 계산할 수 없다. 대신 1단계 A vs B(같은 정책, paired)를 쓴다.

## 제출·판정
- 체인 `vla_residual/chain_t045.sh`: GPU 0 전용, 한 번에 1개, 다른 GPU에 배정되면 REFUSE 후 `-rN`으로 다시 제출한다.
  1. `t045-crn-s0`
  2. `/outputs/StochRL/t045/GO`가 생기면 `t045-crn-s1`, `t045-crn-s2`. `STOP`이면 종료한다.
- keep 기준(L1): once ≥ 0.72 그리고 end ≥ 0.60.
- 최종 비교: E2 평균 0.752/0.662(aulc, seed 분산 포함)과 gradient 분산·adv 0 비율 변화를 함께 본다.

## 예산 (상한 4.8 GPU-h, 사람 승인)

| 항목 | GPU-h |
|---|---|
| 1단계 timing 시험 | 0.05 |
| 1단계 본 측정(init 24 × 4 조건 + e2 16 × 4 조건, 1983 s) | 0.55 |
| 검증(crn + E2 비트 비교 403 s, chunk0 원인 ~60 s) | 0.13 |
| smoke 3회(키 미선언 실패 13 s, save_interval assert 실패 197 s, 통과 575 s) | 0.22 |
| **사전 사용 합계** | **0.95** |
| run 3개 × 약 1.25 (E2·T032·T044 실측 1.23–1.25) | 3.75 |
| **예상 총합** | **4.70** |

- 체인 예산 가드: results.tsv의 t045-* gpu_h + 사전 사용분 + 1.3이 4.8을 넘으면 그 run을 SKIP한다.
- run이 1.3 h를 넘으면 s2가 SKIP될 수 있다. 그때는 L1이 판단한다.
