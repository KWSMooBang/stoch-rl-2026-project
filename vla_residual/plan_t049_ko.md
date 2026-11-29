# T049 — max-V 점수 GRPO (구현 · 검증 · 예산)

- 날짜 2026-11-29 / 브랜치 `exp/maxv-score`(`origin/exp/vhat-score` 573e16d에서 분기) / worktree `/workspace/StochRL/.claude/worktrees/maxv-score`
- 질문: 실패 episode에 16 결정 중 "가장 가까이 간 순간"의 V̂_end를 점수로 주면 E2(3 seed 평균 0.752/0.662, s0 0.742/0.625)보다 나아지는가?
- 점수는 사람이 제시한 구조를 그대로 쓴다. 계수, 평활화, λ는 쓰지 않는다.
  $$R_i = 1\ (\text{성공}),\qquad R_i = \max_{t=1..16} \hat V_{\text{end}}(s_t)\ (\text{실패})$$
- E2와 다른 점은 점수 하나다. GRPO advantage(그룹 z-score), 관측, α, lr, epoch, eval은 E2와 같다. gate는 꺼져 있다.
- L1이 사전에 기록한 위험 두 가지(한 프레임의 튐을 잡는 해킹, 실패 점수가 1에 가까워 간격이 좁아지는 문제)는 설계에 반영하지 않았다. 지표로만 감시한다.

## 1. 구현 (`vla_residual/core.py` `_vmax_score`)
- 플래그: `env.{train,eval}.vla_residual.vhat_score=True` + `vhat_score_mode=max`. yaml 기본값은 `mean`이고, 이때는 T048 경로를 그대로 탄다. `vhat_score=False`(E2)이면 점수 코드를 전혀 타지 않는다.
- `s_t`는 결정 t의 관측 상태(행동 전)다. V̂_end 입력은 그 상태를 만든 π0.5 forward의 `feat_raw`다. 예측기는 T048과 같은 `Potential("vla", root=/outputs/StochRL/t036/predictors)`(Platt 보정)다.
- RLinf GRPO는 첫 done까지 보상을 할인 없이 더해 episode 점수로 쓴다. 그래서 env는 결정마다 다음 보상을 준다(M_0 = 0, M_t = 진행 중 결정까지의 V̂ 최댓값).
  - 성공이 아닌 결정 t: `M_t − M_{t−1}`(최댓값이 오를 때만 0보다 크다)
  - 성공 결정 k: `1 − M_{k−1}`(sparse 1에 −M_{k−1}을 더한 값이다). 음수가 될 수 없고, RLinf는 보상을 자르지 않는다.
  - 첫 done 뒤: sparse(0). RLinf가 mask로 버린다.
  - 결과: 실패하면 합이 M_16 = max_t V̂, 성공하면 합이 정확히 1이다.
- **수치 처리 하나**: V̂_end를 2^-20 격자로 내림한다(변화 < 1e-6, 1 미만 유지). 이렇게 하면 증분과 `1 − M`이 float32로 정확해서 RLinf 합이 식과 비트 단위로 같다. 내림이 없으면 성공 점수가 0.99999994처럼 흔들린다. 그러면 전원 성공 그룹(E2에서 advantage 0)이 z-score에서 ±0.03 정도의 가짜 advantage를 받는다. 계수나 평활화가 아니고 점수 값도 바꾸지 않는 float 정밀도 조치다.
- eval split: 보상은 바꾸지 않는다. episode마다 `vs_vmax`(16 결정 V̂ 최댓값)와 `vs_v`(평균)를 로그한다.
- 로그: `train_episodes.jsonl`에 `vs_vmax`, `vs_v`, `vs_score`. T045 rollout npz의 `score`는 max 점수다(t045_gradstats의 nsr8과 adv 0 비율이 이 점수를 쓴다).
- 실행: `run_t049.sh vmax <seed>` = `run.sh grpo` + 플래그 4개 + 로그 옵션(`log_rollouts`, `save_interval=9`). 학습이 끝나면 `t045_metrics`와 `t049_metrics`를 돌린다.
- `t049_metrics`(`metrics.json["t049"]`)
  - 업데이트별: adv 0 비율(점수 기준, sparse 기준), 학습 성공률, 성공까지 결정 수, 점수 평균
  - 해킹 지표: 실패 episode 중 max V̂ > 0.5 비율, max V̂ 평균·중앙값·90%, 평균 V̂(비교용), 점수 간격 1 − max V̂의 중앙값·10%·최솟값. summary에 first9/last9/기울기가 들어간다.
  - 전체 학습 실패 max V̂ 분포(히스토그램, 간격 분위수)와 앞 1/3 대 뒤 1/3 비교
  - held-out: 평가마다 실패(once 거짓) episode의 max V̂ 평균·중앙값·90%·>0.5 비율, end-실패의 max V̂
  - E2 3 seed 기준값(t048_metrics와 같은 정의)

## 2. 학습 전 검증 (`vla_residual/validate_t049.py`, `/outputs/StochRL/t049/val/`)
| 검사 | 결과 |
|---|---|
| unit(CPU) 원형 궤적 5개를 env 코드와 RLinf `calculate_scores`에 통과 | 이른 성공(k=4) 1.0 = 늦은 성공(k=13) 1.0 > 실패(평소 0.1, 한 프레임 0.95) 0.95 > 실패(0.5 평탄) 0.5 > 실패(0.05) 0.05. 식과 일치 |
| unit 임의 궤적 400개(50 그룹, 40개는 V̂를 0.6~0.999로 올림) | RLinf 점수 = 식(오차 0.0). 성공 점수는 모두 정확히 1.0. GRPO advantage = 식의 z-score(오차 2.5e-7), 유효 결정에 같은 값, done 뒤는 mask |
| unit 성공 > 실패 | 임의 궤적에서 성공 최소 1.0 > 실패 최대 0.999996. V̂_end는 Platt sigmoid이고 캐시 전체(802,816 × 16) 최댓값이 0.999975 < 1 |
| unit 실패끼리 순서 | 실패 점수 순서 = max V̂ 순서(전체 argsort와 그룹 안 모든 쌍) |
| unit 전원 성공 그룹(성공 결정 8가지, V̂ 임의) | 점수 모두 1.0, advantage 정확히 0 |
| unit eval split | 보상 불변, `vs_vmax` 로그 정확 |
| unit 회귀 | mean 모드(T048)가 여전히 T048 식과 일치 |
| env(GPU 1): train split, 32 env × 2 rollout(64 episode, 8 그룹), 같은 seed·같은 u, off → max → off | §2-env 아래 |
| held-out V̂_end vs T036 | V̂ 계산 경로(`vs_pot`, `feat_raw`)는 T048과 같다. T048 `/outputs/StochRL/t048/val/heldout.json`(1024 결정 비트 일치)을 재사용하고 다시 돌리지 않는다 |
| smoke | §2-smoke 아래 |

### 2-env (GPU 1, 430 s, `val/env.json`). all_pass
- max-run 보상의 RLinf 점수 = V̂_end를 따로 계산하고 성공 결정으로 만든 식(2^-20 격자 기준 오차 0.0, 격자 전 값 기준 8.9e-7). 성공 점수는 모두 정확히 1.0이다. jsonl `vs_score`가 일치하고, 결정별 지급액 오차는 0이다.
- 동역학: off vs max의 관측 일치 0.778 = off vs off2 0.778(첫 run의 비결정성). max vs off2 0.973, term 1.0. 플래그는 동역학을 바꾸지 않는다. off 보상은 {0,1}이다.
- adv 0 그룹: sparse 0.125 → max 점수 0.0. 학습 성공률 0.22.
- **초기 정책(residual 거의 0)에서도 실패 50 episode의 max V̂가 높다: 중앙값 0.863, 90% 0.965, > 0.5 비율 0.90, 1과의 간격 중앙값 0.137.** L1 위험 2(간격이 좁음)는 학습 전부터 있다. 명세대로 설계는 바꾸지 않고 지표로만 감시한다.

### 2-smoke (`/outputs/StochRL/t049/smoke/`, 3 업데이트, val/save 2, eval 32, 597 s)
- rc 0, peak VRAM 17.0 GB. `metrics.json`에 `t045`와 `t049`가 생성됐다.
- 업데이트별 adv 0 비율: 점수 0/0/0, sparse 0.63/0.50/0.38
- 실패 max V̂ > 0.5 비율 0.72/0.75/0.66, 중앙값 0.64/0.77/0.74, 90% 0.95/0.95/0.97, 간격 중앙값 0.36/0.23/0.26(실패 평균 V̂는 0.18~0.25)
- held-out(32개) 실패 max V̂ 중앙값 0.82/0.78
- 값 비교: T048 env 검사의 실패 평균 p는 0.27이었다. 같은 실패 episode에서 max는 평균보다 약 3배 높다.

## 3. runs와 판정
| run_id | 내용 | 비교 대상 |
|---|---|---|
| t049-maxv-s0 | seed 0 | t022-grpo-s0 (0.742/0.625) |
| t049-maxv-s1, s2 | `/outputs/StochRL/t049/GO`일 때만 | t030-grpo-s1, s2 |
- 체인: `chain_t049.sh` → `submit_t049.sh`. harness는 비어 있는(< 1000 MiB) GPU 중 번호가 가장 낮은 것을 준다. 그래서 그 GPU가 0 또는 1일 때만 제출한다(지금은 GPU 0을 외부 프로세스가 17.4 GB 쓰고 있어서 1이 잡힌다).
  - 그 밖의 GPU가 잡히면 `run_t049.sh`(그리고 `run.sh`)가 REFUSE하고, 체인이 `-rN`으로 다시 낸다. GPU 3은 절대 쓰지 않는다.
  - 로그: `/outputs/StochRL/t049/chain.log`
- keep 기준(L1): once ≥ 0.72 그리고 end ≥ 0.60.

## 4. 예산 (상한 4.5 GPU-h)
- 사전 사용(harness 밖, GPU 1): env 검사 434 s + smoke 597 s = **0.29 GPU-h**. held-out은 T048 결과를 재사용했다(0). 합계 약 0.29 + 3.9 = 4.19. unit은 CPU다.
- run 3개 × 약 1.3 = 3.9.
- 체인 예산 가드: 사용량(results.tsv의 t049-* + 사전 사용) + 1.3 > 4.5이면 그 run을 건너뛴다.
