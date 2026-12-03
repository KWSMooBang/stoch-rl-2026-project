# T057 2단계 — SAC 재학습 설계 (제출 전, 사전 등록)

- 근거: `/outputs/StochRL/t057/diagnosis_ko.md`
  - μ 붕괴의 원인은 anchor 미적용이다(Ray actor 클래스 patch 무효).
  - σ 폭주의 원인은 α=1e-3의 엔트로피 항이다(temperature).
  - 공통 경로 버그는 없다.
- 브랜치 `exp/sac-diagnose`. 실행은 `vla_residual/run_t057.sh <variant> 0`(→ `run.sh sac`, `VR_CFG`)이다. 체인은 `vla_residual/submit_t057.sh`다.

## run (최대 3개 중 2개, 우선순위 순)
| run | config | T022 SAC 대비 바뀐 것 | 이유 |
|---|---|---|---|
| **t057-sac-s0** | `configs/t057_sac.yaml` | ① anchor 1.0·‖tanh μ‖²를 모델 Q-forward로 실제 적용(`actor.model.vr_anchor: 1.0`, `algorithm.vr_anchor: 0`) ② log σ 상한 −1.5(`actor.model.vr_init.logstd_range: [-5, -1.5]`, 초기 −2는 그대로) | 1단계에서 찾은 두 원인을 고친 SAC다. smoke 결정적 held-out 64 = 0.594(B0 0.609, 5승 6패) |
| **t057-sac-temp-s0** | `configs/t057_sac_temp.yaml` | ① anchor 실제 적용 ② **α 고정 1e-4**(`alpha_type: fixed_alpha`, entropy 항 ≈ 4e-4/결정 < 성공 보상률 0.02/결정의 1/10). σ 상한 없음(stock (−5, 2)) | 사람 가설(temperature)을 직접 시험한다. 명세의 두 선택지 중 이쪽을 고른 근거: smoke에서 α 1e-4이면 log σ가 640 업데이트 뒤 −1.47로 억제됐다(α 1e-3은 32 업데이트에 −0.58). auto-tune + target ≈ 초기 entropy(−4.3)는 α가 1e-3에서 출발하고 줄어드는 속도가 느려(T022: 200 epoch에 1e-3 → 1.4e-4) 첫 epoch의 폭주를 못 막는다 |
| t057-dagger-s0 | — | **SKIP** | 고칠 라벨 버그가 없다(라벨·student 모두 u 공간으로 일치, 패치 0001 무영향). 붕괴 원인은 특권 정보 격차다. 예산상 우선순위 3도 SKIP |

공통(T022 SAC와 같음):
- 0.12M step 목표: 330 epoch × 64 결정 × 32 env(≈0.1M env step)
- UTD 1, batch 512, γ 0.96, τ 0.005, critic-only warmup 30 epoch, actor lr 1e-4, critic lr 3e-4
- target entropy −7(sac-s0, auto-tune α₀ 1e-3)
- eval: 110, 220, 330 epoch에 held-out 128(결정적, mean)
- seed 0
- `VR_DIAG=1`로 actor 업데이트마다 μ, σ, log π를 `$RUN_DIR/sac_diag.*.jsonl`에 남긴다.

## 비교 기준 (held-out 128, success_once/at_end)
| 기준 | once / end |
|---|---|
| B0 | 0.586 / 0.570 (T022 val), 0.574 / 0.543 (T050 재측정) |
| T022 SAC (붕괴) | 0.031 / 0.000 |
| E2 GRPO s0 | 0.742 / 0.625 |
| PPO s0 | 0.688 / 0.508 |
| PPO + 거리 PBRS (3 seed) | 0.760 / 0.594 |

## 사전 예측
- **t057-sac-s0**
  - 붕괴하지 않는다. 마지막 held-out once ≥ 0.50이고 paired vs B0 CI가 −0.10 아래로 내려가지 않는다.
  - anchor λ=1은 |tanh μ|를 ~0.01에 묶는다(smoke). 그래서 B0보다 크게 좋아지지도 않을 것이다(예상 0.55–0.65). PPO/GRPO 수준(≥ 0.69)에 이르면 예측 밖이다.
- **t057-sac-temp-s0**
  - 붕괴하지 않는다(once ≥ 0.45).
  - σ 상한이 없어 log σ가 −1.5 근처에서 더 오를 수 있다. train 성공률과 held-out은 sac-s0와 같거나 약간 낮을 것이다.
  - sac-s0와 차이가 CI 안이면 “temperature를 1e-4로 낮추는 것 = σ 상한과 같은 효과”로 해석한다.
- 판정 지표:
  - 마지막 eval의 once/end와 paired vs B0(95% bootstrap CI)
  - `sac_diag`의 log σ·|tanh μ| 궤적
  - train 성공률(200 episode 창)

## 예산 (상한 3.6 GPU-h)
| 항목 | GPU-h |
|---|---|
| 1단계 진단·smoke(5회, GPU 2) | 0.83 |
| t057-sac-s0 (T022 SAC 실측 1.33) | ≈1.35 |
| t057-sac-temp-s0 | ≈1.35 |
| 합계 | ≈3.53 |
- 체인이 results.tsv의 실제 t057-* gpu_h + 0.83을 보고, 다음 run이 3.6을 넘으면 SKIP한다(sac-temp가 먼저 빠진다).
- RUN_HOURS = 1.35×1.4+0.2 ≈ 2.1 h.

## GPU 규칙 (사람 지시 2026-12-03)
- run_t057.sh는 CUDA 전에 GPU를 검사한다. 허용 GPU는 `/outputs/StochRL/t058/GPU0_RESERVED`가 없으면 {0, 2}, 있으면 {2}다. 그 밖이면 exit 3으로 끝내고 체인이 `-rN`으로 재제출한다.
- `rc_common`도 `VR_ALLOWED_GPUS`를 읽는다.
- 체인 제출 조건(모두 만족해야 함):
  - 하네스가 줄 GPU(가장 낮은 < 1000 MiB)가 허용 목록에 있다.
  - t057 run이 queued·running 0개다.
  - `flock -n /outputs/StochRL/gpu2.lock`이 성공한다.

## GPU 규칙 변경 (L1, 2026-12-03, 사람 승인)
- 허용 GPU를 {1, 2}로 넓힌다. `GPU0_RESERVED`가 없으면 0도 허용한다. 3 이상은 계속 금지다.
- GPU 1은 UNITAS가 쓰지 않을 때만 쓴다. 체인 제출 직전과 run 시작 직전(`run_t057.sh`, CUDA 전) 두 번, GPU 1 여유가 18 GB 이상인지 확인한다. 아니면 exit 3으로 끝내고 체인이 `-rN`으로 재제출한다.
- 나머지 제출 조건(t057 동시 1개, `gpu2.lock`)은 그대로다.
- 변경 전 체인(18:05 시작)은 아무것도 제출하지 않은 채 멈추고, 새 스크립트로 다시 시작했다.
