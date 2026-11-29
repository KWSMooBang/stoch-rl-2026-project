# T048 — V̂ 점수 GRPO (구현 · 검증 · 예산)

- 날짜 2026-11-29 / 브랜치 `exp/vhat-score`(`origin/exp/competence-gate` 737e220에서 분기) / worktree `/workspace/StochRL/.claude/worktrees/vhat-score`
- 질문: GRPO episode 점수를 `1[성공]`에서 `R = 1[성공] + λ/16 Σ_t p_t`(λ=0.5)로 바꾸면 advantage 0 그룹이 사라지고 E2(0.752/0.662)보다 나아지는가? 보상 해킹은 없는가?
- E2와 다른 점은 점수 하나다. gate는 꺼져 있다(g=1). 관측, α, lr, epoch, eval은 E2와 같다.
- GPU: 명세는 GPU 0이었다. GPU 0을 외부 프로세스(17.4 GB)가 계속 점유해서, 사람 지시(2026-11-29, 이 세션에서 직접 확인)로 **GPU 1**로 바꿨다. GPU 0·3은 쓰지 않는다.

## 1. 점수 구현 (`vla_residual/core.py` `_vhat_score`)
- 점수 정의: `p_t = 1`(결정 t 전에 이미 성공) 또는 `V̂_end(s_t)`. `s_t`는 결정 t의 관측 상태다. 입력은 그 상태를 만든 π0.5 forward의 `feat_raw`이므로 추가 forward가 없다. 예측기는 `Potential("vla", root=/outputs/StochRL/t036/predictors)`이다.
- RLinf GRPO는 episode 점수를 첫 done까지의 무할인 보상 합으로 계산한다(T028). 그래서 env가 결정마다 아래 보상을 준다.
  - 매 결정 t(episode가 진행 중일 때): `λ/16 · p_t`
  - 성공 결정 k: 위에 더해 `1 + λ/16 · (16 − k)`. 성공 뒤 결정은 p=1로 채운다(흡수 상태).
  - 첫 done 뒤의 결정: sparse 보상만 준다. 그 값은 0이고, RLinf도 이 구간을 버린다.
  - 결과: 무할인 합이 정확히 `R`이다. advantage는 RLinf 기본 GRPO(그룹 z-score)를 그대로 쓴다.
- 이 점수는 train split에만 적용한다. eval split은 보상을 바꾸지 않고, episode마다 `vs_v`(16 결정 V̂ 평균)와 `vs_p`를 로그만 한다.
- 플래그: `env.{train,eval}.vla_residual.vhat_score=True`, `vhat_score_lambda=0.5`(yaml에 선언). 끄면 해당 코드 분기를 타지 않는다.
- 로그
  - `train_episodes.jsonl`에 `vs_p`, `vs_v`, `vs_score`를 추가한다.
  - T045 rollout 로그(cherry-pick 7b1a105, 7b49a5d)에 `score`를 추가한다. `t045_gradstats`는 `score`가 있으면 그것을 GRPO 보상으로 쓴다(nsr8, adv 0 비율).
  - `train_crn`은 False(기본값)다.
- 실행: `run_t048.sh vscore <seed>` = `run.sh grpo` + 플래그 + 로그 옵션(`log_rollouts`, `save_interval=9`). 학습 후 `t045_metrics`와 `t048_metrics`를 돌린다.
- `t048_metrics`(`metrics.json["t048"]`)
  - 업데이트별: adv 0 비율(점수 기준·sparse 기준), 학습 성공률, 해킹 지표(실패 episode 중 평균 p > 0.5인 비율과 평균 p, 기울기), 성공까지 결정 수
  - held-out: 평가마다 실패 episode의 평균 V̂_end
  - E2 3 seed 기준값(같은 정의, 로그에서 계산): adv 0 비율 0.176/0.176/0.218, 성공까지 결정 수 7.53/7.54/7.35

## 2. 학습 전 검증 (`vla_residual/validate_t048.py`, `/outputs/StochRL/t048/val/`). 모두 통과했다.
| 검사 | 결과 |
|---|---|
| unit(CPU): 원형 궤적 4개를 env의 `_vhat_score`와 RLinf `calculate_scores`에 통과(두 성공은 같은 V̂ 경로 0.3→0.9) | 일찍 성공(k=4) 1.420 > 늦게 성공(k=13) 1.313 > 실패(V̂ 0.8) 0.400 > 실패(V̂ 0.05) 0.025. 식과 일치 |
| unit: 임의 궤적 400개(50 그룹) | RLinf 점수 = 식(최대 오차 3.6e-7). GRPO advantage = 식의 z-score. 유효 결정마다 같은 값, done 뒤는 mask |
| unit: λ=0이면 보상이 sparse와 비트 동일. eval split은 보상 불변. eval p 로그 정확 | 통과 |
| unit: Platt 단계가 `t036/vhat_end_all.npz`의 raw→보정 값을 재현 | 최대 오차 1.2e-7 |
| env(GPU 1): train split, 32 env × 2 rollout(64 episode, 8 그룹), 같은 seed·같은 u, 순서 off → on → off | on-run 보상의 RLinf 점수 = 따로 계산한 V̂_end와 성공 결정으로 만든 식(오차 2.1e-7). jsonl `vs_score` 일치. 보상 − sparse = λ/16(p + 꼬리)(오차 6e-8) |
| env: 동역학 | on vs off 관측 일치 0.778 = off vs off2 0.778(첫 run의 비결정성). on vs off2 0.973, term/trunc 1.0. 플래그는 동역학을 바꾸지 않는다 |
| env: adv 0 그룹 | sparse 0.125 → 점수 0.0. 실패 50 episode 평균 p 0.27, p > 0.5 비율 0.16 |
| held-out(GPU 1): eval split, residual 0, 앞 64개 id, env V̂_end vs T036 `b0_gates.parquet` `v_end`(GPU 0) | 1024 결정 모두 비트 일치(최대 차 0) |
| smoke(`/outputs/StochRL/t048/smoke/`, 3 업데이트, val/save 2, eval 32) | rc 0, peak VRAM 17.0 GB, `metrics.json`의 `t045`·`t048` 생성. 업데이트별 adv 0 비율: 점수 0/0/0, sparse 0.63/0.25/0.50. 실패 p > 0.5 비율 0.02/0.20/0.11 |

- "끄면 E2와 비트 동일"의 근거: (1) 플래그를 끄면 새 코드 분기를 타지 않는다. 추가된 T045 로그 코드도 `log_rollouts`가 켜져야만 동작하는 로그다. (2) λ=0 unit에서 보상이 sparse와 비트 동일하다. (3) env 경로에서 on/off가 같은 상태 분포를 낸다(위 표). E2 학습 자체를 같은 seed로 다시 돌려 보지는 않았다.
- 명세 단위 테스트의 순서 "일찍 > 늦게 > 실패(V̂ 높음) > 실패(V̂ 낮음)"는 두 성공이 같은 V̂ 경로일 때 성립한다. 적대적 경우에는 늦은 성공이 이길 수 있다: 늦은 성공(k=14, V̂ 0.9) 1.456 > 이른 성공(k=3, V̂ 0.2) 1.425. 이것은 식의 성질이다. 보너스 차이는 최대 λ이므로 성공/실패 순서는 절대 뒤집히지 않는다(성공 ≥ 1 > λ ≥ 실패).
- T018 feature cache(`/workspace/stochrl_t018/cache`)가 지워져 있어, `vhat_end_all.npz`를 feature에서 다시 계산하는 비교는 할 수 없었다. 대신 Platt 단계 재현과, env V̂_end와 T036 held-out 값의 비트 일치를 확인했다.

## 3. runs와 판정
| run_id | 내용 | 비교 대상 |
|---|---|---|
| t048-vscore-s0 | seed 0 | t022-grpo-s0 (0.742/0.625) |
| t048-vscore-s1, s2 | `/outputs/StochRL/t048/GO`일 때만 | t030-grpo-s1, s2 |
- 체인: `go_t048.sh`(검증 + smoke gate) → `chain_t048.sh` → `submit_t048.sh`. `T048_GPU=1`이다.
  - GPU 1이 비고(< 1000 MiB) GPU 0이 차 있을 때만 제출한다(harness는 가장 낮은 번호의 빈 GPU를 준다).
  - 다른 GPU가 잡히면 `run_t048.sh`가 REFUSE하고, 체인이 `-rN`으로 다시 낸다.
  - 로그: `/outputs/StochRL/t048/chain.log`
- keep 기준(L1): once ≥ 0.72 그리고 end ≥ 0.60. 해킹 지표가 계속 오르는데 held-out이 떨어지면 L1이 사람에게 묻는다.

## 4. 예산 (상한 4.5 GPU-h)
- 사전 사용(harness 밖, GPU 1): env 검사 429 s + held-out 164 s + smoke 587 s = **0.33 GPU-h**. unit은 CPU다.
- run 3개 × 약 1.3(E2·T045·T046 실측 1.22–1.33) = 3.9. 합계 약 4.2.
- 체인 예산 가드: 사용량(results.tsv의 t048-* + 0.33) + 1.3 > 4.5이면 그 run을 건너뛴다.
