# T044 — 시작 상태 은행(reset bank) curriculum을 GRPO residual(E2)에 적용 (제출 전 계획)

사람 지시(2026-11-28)에 따른 실험이다. 학습 episode를 처음 상태뿐 아니라 과제 중간 단계의 실제 상태(T017 train split snapshot)에서도 시작한다. 평가는 E2와 같다(처음 상태, held-out 128).
질문: all-fail 그룹이 줄고 후반 단계 학습이 늘어서 E2(0.752/0.662)보다 once·end가 나아지는가?

- 브랜치: `exp/reset-bank`. `exp/residual-input`(0b2d9ca, E2와 같은 코드·config)에서 분기했다. RLinf submodule은 b665e18이다.
- GPU 0만 썼다(검증·smoke 모두 `CUDA_VISIBLE_DEVICES=0`, 다른 GPU면 스크립트가 REFUSE).

## 1. restore 코드 출처 (cherry-pick 하지 않음)
- T026의 복원 절차(`origin/exp/branch-adv`의 `repcritic/t026_branch.py` `restore_multi`, 복원 테스트 12/12)와 같은 코드가 이 브랜치의 `repcritic/e02_branch.py`에 이미 있다. 둘 다 T017 `snapshot_batch` 형식을 쓴다.
- 그래서 cherry-pick 대신 같은 절차를 **행 단위 복원 함수**로 다시 썼다: `vla_residual/reset_bank.py` `restore_rows`.
  - 순서: 해당 행을 snapshot의 eid로 reset(물체·배경 선택) → physx 상태를 `set_state_dict(state, env_idx=bank 행)`로 그 행에만 씀 → controller target, `consecutive_grasp`, `episode_stats`, `_elapsed_steps`, `prev_step_reward`를 행 단위로 덮어씀 → 관측을 다시 렌더링.
  - 차이점은 하나다. T026은 32 env 전체를 snapshot으로 덮었다. T044는 C0 그룹이 섞여 있어 bank 행만 덮는다.

## 2. 범주 정의와 상태 수 (T017 train split 350 ep, 특권 라벨은 분류에만 쓰고 정책 관측에는 넣지 않는다)
공통 조건: 1 ≤ d ≤ 14(남은 결정 ≥ 2), **결정 d 이전에 성공이 한 번도 없음**(sim step [0, 5d)에 step_success 없음, src_on_target 아님).

| 범주 | 정의 (결정 d의 `privileged/epXXXXXX.npz`) | 상태 수 | episode 수 | 평균 d | 로그 episode 성공률 |
|---|---|---|---|---|---|
| C0 | 기존 reset(결정 0, 새 train episode id) = E2 경로 | – | – | 0 | – |
| C1 잡기 직전 | phase approach(잡은 적 없음, 손가락 접촉 없음) + 그리퍼–물체 < 8 cm(T026 기준) + 손가락 열림(qpos ≥ 0.03) | 230 | 181 | 3.9 | 0.53 |
| C2 잡은 직후/들어 올리는 중 | 지금 잡고 있음 + 물체–접시 수평 거리 ≥ 5 cm + 물체 상승 < 3 cm(결정 0 대비) | 155 | 144 | 4.3 | 0.87 |
| C3 운반 중 | 지금 잡고 있음 + 물체–접시 수평 ≥ 5 cm + 물체 상승 ≥ 3 cm | 257 | 214 | 4.5 | 0.97 |
| C4 접시 위, 놓기 직전 | 지금 잡고 있음 + 물체–접시 수평 < 5 cm(아직 on target 아님) | 136 | 134 | 5.4 | 1.00 |

- 합계 778 상태. 결정 분포는 C1 d=2(139), C2 d=3(73), C3 d=3–4(194), C4 d=4–5(107)에 몰려 있다.
- 제외: grasp_contact·post_grasp_lost(C5 회복, 2차)와 성공 뒤 상태(C6, 2차).
- 은행 파일: `vla_residual/t044_bank.json`(커밋, sha256 e7c4b091…), 사본 `/outputs/StochRL/t044/bank.json`, 요약 `bank_summary.json`. 생성: `python -m vla_residual.reset_bank --build`.

## 3. 혼합과 학습 설정
- **그룹 단위로 범주를 뽑는다**: train env의 full reset마다(=rollout epoch마다) 4 그룹(32 env / 8) 각각에 대해 C0 0.5, C1–C4 각 0.125.
  - 범주 안에서는 상태를 균등하게 뽑는다. 뽑기는 별도 RNG(`7919·seed + 44`)를 쓴다. 그래서 C0 그룹의 eid 뽑기와 π0.5 noise 흐름은 E2와 같은 generator를 쓴다.
  - **그룹 8 env는 같은 snapshot**에서 시작한다(아래 검증 2).
- **남은 시간**: 복원한 행은 `dec = d`로 시작한다. 관측의 t/16 = d/16이고, dec가 16이 되면 truncation한다(남은 결정 16 − d).
- **평가 env는 바뀌지 않는다**(`reset_bank`는 train split 전용, assert). eval seed 1000, held-out 128, 같은 noise.
- 나머지(보상 = 첫 성공 +1 종료, α, 관측 2092, MLP, lr 1e-4, update_epoch 4, 27 epoch × 2 rollout epoch × 32 env × 16 결정, seed)는 E2와 같다.
- **config diff** (`vla_residual/t044_config_diff.txt`): E2 run(t022-grpo-s0, t030-grpo-s1, s2)에 저장된 override와 T044 override를 compose해 비교했다. 다른 줄은 `env.train.vla_residual.reset_bank`(null → 위 설정), `log_path`, `experiment_name`뿐이다.
- **env step 맞춤에 대한 설명**: 이 GRPO 설정은 env마다 rollout epoch당 동기화된 episode 1개(16 결정 slot)를 돈다(auto_reset 없음). π0.5는 끝난 slot에서도 돈다.
  - 그래서 **rollout slot 수(=env step 예산 27,648 결정 slot, update 수, GPU 시간)를 E2와 똑같이 맞춘다**. episode 수도 1728로 같다.
  - 은행 episode는 짧으므로(남은 결정 16 − d) **실제 실행 결정 수는 E2(24,300–24,600)보다 줄어든다**. 이 값과 episode 수를 `analyze_t044.py`로 기록한다.
  - 실행 결정 수를 E2와 맞추려면 epoch를 약 1.3배 늘려야 한다. 그러면 run당 GPU-h가 1.3에서 약 1.7로 늘어 상한(4.5)을 넘는다. 그래서 하지 않았다.
- 실행 도구
  - `vla_residual/run_t044.sh <seed>`: GPU 0 가드 → `run.sh grpo <seed> env.train.vla_residual.reset_bank={...}`
  - `vla_residual/submit_t044.sh`: GPU 0 전용 순차 체인 + GO/STOP 관문(T042 체인과 같은 구조)
  - `run.sh` 수정: asset symlink를 `ln -sfn $VR_ASSETS`(기본 `/workspace/stochrl_t042/maniskill_assets`)로 바꿨다(t016 경로는 지워져 dangling).
- 학습 로그: `train_episodes.jsonl`에 `cat`(0–4), `d0`, `n_reset`, `slot`을 더 쓴다. `bank_resets.jsonl`에 reset마다 그룹별 범주·eid·d를 쓴다.

## 4. 학습 전 검증 (`/outputs/StochRL/t044/val/`, GPU 0, `vla_residual/validate_t044.py`)
### 4.1 복원 → π0.5 base 행동 vs 원 episode 기록 (`restore.json`, 범주당 8 상태 = 32)
| 항목 | 결과 |
|---|---|
| `_elapsed_steps` = 5d | 32/32 |
| 복원 qpos vs 로그 state | 최대 차 **0.0**(비트 일치) |
| 복원 이미지 vs 로그 rgb | 평균 \|Δ\| 최대 0.0066(0–255 단위) |
| 로그 noise로 다시 계산한 첫 chunk vs 로그 chunk | 최대 차 중앙값 0.0025, < 0.01인 비율 0.94 |
| **결과 일치율(로그 noise로 π0.5 끝까지)** | **success_once 32/32 = 1.00**, success_at_end 31/32 = 0.97 |
| 범주별 once(복원 / 로그) | C1 0.625/0.625, C2 0.875/0.875, C3 1.0/1.0, C4 1.0/1.0 |

- 첫 chunk 차이는 bf16 batch 구성 차이다. T026 복원 테스트에서도 최대 0.0036이었고, 같은 상태(ep435244_d03)는 T026 0.0032, 이번 0.0032로 같다.
- 판정 기준(T026 방식: 결과 일치)을 통과했다. 처음 기준(chunk 차 < 1e-3)은 bf16 수준보다 엄격해서 바꿨다(코드 주석에 기록).

### 4.2 그룹 안 초기 상태 동일성 + 남은 결정 (`group.json`, 실제 설정 p_c0 0.5, reset 4번 = 16 그룹)
| 항목 | 결과 |
|---|---|
| 범주·d·eid가 그룹 8 env에서 같음 | 16/16 |
| qpos가 그룹 안에서 비트 동일 | 16/16 |
| 특권 pose(물체·접시·그리퍼, 손가락) 그룹 안 최대 차 | bank 1.1e-5 m / C0(=E2 방식) 4.9e-6 m |
| 렌더 이미지 그룹 안 평균 \|Δ\| | bank 0.0022 / C0 0.0026(재렌더 차 0) |
| bank 행 qpos vs 로그 | 최대 차 0.0 |
| 관측 t = d/16 | 통과 |
| u=0으로 끝까지: 은행 행이 16 − d 결정 뒤 truncation(또는 그 전에 성공 종료) | 16/16 |
| 범주 뽑힘 | C0 5, C1 1, C2 5, C3 2, C4 3 |

- C0 그룹 자체가 행 사이에서 비트 동일하지 않다(GPU scene별 좌표 offset의 float 오차). 은행 그룹도 같은 수준이다.
- **참고(위험 요인)**: u=0(base)일 때 **C1–C4 그룹 11개는 모두 성공(1.0)** 했다. C0는 0.375였다.
  - 학습 중에는 탐색 noise가 base를 흔들어 성공률이 떨어지므로(T035: 0.2 vs 0.55) 신호가 생길 수 있다.
  - 하지만 C3·C4는 all-success 그룹(advantage 0)이 많이 나올 수 있다. 사전 등록 지표에 범주별 all-fail/all-success 비율을 넣었다.

### 4.3 범주 비율 0%(전부 C0) = E2 경로 (`c0.json`)
- (a) 행 단위 복원이 다른 행을 건드리는가: C0 행의 state dict 최대 차 2.4e-7(float32 ulp 수준), 이미지 평균 \|Δ\| 0.0005. reset을 두 번 하면 비트 동일하다.
- (b) E2 env(reset_bank null) vs 은행 env(p_c0 = 1.0)를 같은 seed·같은 residual 수열로 돌렸다(순서 E2, P1, E2b, P1b, 16 결정, 32 env).
  | 비교 | 결정 0 비트 동일 | 전체 결정 states 비트 동일 비율 | eid | 성공 일치 |
  |---|---|---|---|---|
  | P1 vs E2b | 예 | **1.000** | 같음 | 1.0 |
  | P1b vs E2b | 예 | 0.965 | 같음 | 1.0 |
  | P1 vs E2 | 예 | 0.864 | 같음 | 1.0 |
  | **noise floor** E2 vs E2b | 예 | **0.864** | 같음 | 1.0 |
  - 전부 C0이면 E2 경로와 비트 단위로 같다. 남는 차이는 같은 조건 반복(E2 vs E2b)과 같은 크기의 PhysX/π0.5 비결정성이다.

### 4.4 smoke (`/outputs/StochRL/t044/smoke/`)
- `run_t044.sh 0` + `runner.max_epochs=2 runner.val_check_interval=2 runner.save_interval=100 env.eval.rollout_epoch=1`(eval 32 episode), GPU 0, 389 s.
- Ray 전체 경로가 return code 0으로 끝났다. env 로그에 `reset_bank=… probs=[0.5, 0.125, 0.125, 0.125, 0.125]`가 찍혔다. peak VRAM 17.1 GB.
- reset 4번 × 4 그룹 = 16 그룹: C0 5, C1 1, C2 5, C3 2, C4 3 (실제 `bank_resets.jsonl`). 128 episode, 실행 결정 807(E2 같은 slot 수라면 약 900).
- **범주별 학습 중 성공률**(탐색 noise 포함, 2 epoch):

  | 범주 | episode | 성공률 |
  |---|---|---|
  | C0 | 40 | 0.325 |
  | C1 | 8 | 1.000 |
  | C2 | 40 | 0.825 |
  | C3 | 16 | 1.000 |
  | C4 | 24 | 0.958 |

- held-out 32 once/end 0.688/0.656(2 epoch, 판단 근거 아님).
- **위험(사전 기록)**: 학습 중에도 은행 그룹은 대부분 성공한다. all-fail 그룹은 줄겠지만 **all-success 그룹(advantage 0)이 늘 수 있다**. 그러면 bank 그룹 절반이 학습 신호를 거의 주지 않고, 실질 학습 신호는 C0 그룹(전체의 50%)에서만 나온다. 이 경우 E2보다 나빠질 수 있다. 설계는 사람 지시대로 바꾸지 않았다. 판정 때 범주별 all-success 비율로 확인한다.

## 5. runs와 판정 (사전 등록)
| run_id | seed | 비교 대상 E2 (GPU 0) |
|---|---|---|
| t044-bank-s0 | 0 | t022-grpo-s0 (0.742/0.625) |
| t044-bank-s1 (GO일 때) | 1 | t030-grpo-s1 (0.820/0.758) |
| t044-bank-s2 (GO일 때) | 2 | t030-grpo-s2 (0.695/0.602) |

- 체인은 `t044-bank-s0`만 먼저 제출한다. 끝나면 `/outputs/StochRL/t044/GO` 또는 `STOP`(L1이 만든다)을 기다린다.
  - GO → s1, s2를 1개씩 제출한다. STOP → 종료한다. 로그: `/outputs/StochRL/t044/chain.log`
- **keep 기준(L1 판정)**: s0의 **once ≥ 0.72 그리고 end ≥ 0.60**.
- 최종(3 seed): E2 평균 0.752/0.662와 비교한다. 추가로 본다:
  - 범주별 학습 중 성공률(전체, 학습 1/3 구간별): `python vla_residual/analyze_t044.py --runs t044-bank-s0,...`
  - advantage 0 그룹 비율(8 결과가 모두 같음; all-fail / all-success 분리, 범주별) vs E2
    - **E2 기준값(같은 스크립트)**: zero-adv 그룹 0.176 / 0.176 / 0.218(평균 0.190, 거의 전부 all-fail). 학습 중 성공률 0.226 / 0.261 / 0.204.
    - 주의: 명세의 "그룹 대부분이 advantage 0"과 달리 E2에서 all-fail 그룹은 약 19%다. 학습 중 성공률 약 0.2는 그룹 안 성공 비율이다.
  - preservation/regression: `python vla_residual/analyze_t032.py --alt t044-bank-s0,t044-bank-s1,t044-bank-s2 --out /outputs/StochRL/t044/analysis`(열 이름 "E0" = T044, verdict 줄은 T032 전용이라 무시)
  - episode 수와 실제 실행 결정 수(E2: 1728 episode, 24,335 / 23,796 / 24,595 결정)
- 다른 GPU가 잡히면 `run_t044.sh`가 REFUSE하고 `-rN`으로 다시 제출한다.

## 6. 예산 (상한 4.5 GPU-h, 사람 승인)
| 항목 | GPU-h |
|---|---|
| 검증(복원 단독 1회 + 전체 3회, 중간 수정 포함) | 0.43 |
| smoke (389 s + 기동) | 0.12 |
| **사전 사용 합** | **0.55** (가드에 0.55로 넣음) |
| 본 run 3 × 추정 1.30 (E2 1.23–1.25, 복원 비용 무시 가능) | 3.90 |
| **합계 추정** | **4.45** |

- 가드: results.tsv의 `t044-*` gpu_h 합 + 사전 사용 + 1.30이 4.5를 넘으면 그 run을 SKIP한다.
