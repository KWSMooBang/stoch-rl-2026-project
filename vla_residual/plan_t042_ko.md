# T042 — RL token(RLT)을 residual 입력으로 쓰는 계획 (제출 전)

사람 지시(2026-11-28)에 따른 실험이다. E2(GRPO residual, VLM17 image token 평균 2048)의 actor 관측 앞 2048차원을 **RLT 방식으로 학습한 RL token z_rl(2048)** 로 바꾼다. 나머지 조건은 E2와 같다.
질문: 복원 목적으로 압축한 VLA 표현이 평균 pooling보다 residual 학습(once·end, 특히 성공 뒤 유지)에 나은가?
- 브랜치: `exp/rlt-residual`. `exp/residual-input`(0b2d9ca)에서 분기했다. RLinf submodule은 b665e18이다.
- GPU 0만 썼다.

## 1. 1단계: RL token 학습 (π0.5 frozen, GPU 0)
### 1.1 설정
- **모델**: RLinf `RLTTokenTransformer`(encoder + 자기회귀 decoder), 746.5M params.
  - 기본값을 그대로 쓴다: input/embed 2048, 2층, 8 head, mlp_ratio 4, dropout 0.
  - RLinf ManiSkill stage-1 예제 값을 쓴다: `rlt_image_only=False`(prefix 전체 = image 3 slot + prompt), `rlt_use_mask=True`.
- **rlt_prefix_seq_len = 968**: 우리 π0.5 prefix의 실제 길이다(3 × 256 image token + prompt 200).
  - 유효 token은 262–265개다(image slot 0의 256개 + prompt).
- **prefix 출처**: π0.5 `build_prefix_cache`의 출력(마지막 층 hidden, [B,968,2048])과 mask다.
  - env와 같은 코드 경로(`core.VLABase.act`, T017에 저장된 noise)로 즉석 계산했다.
  - 디스크에 캐시하지 않았다. 유효 token만 bf16으로 host RAM에 두었다.
- **π0.5 완전 frozen**: vla_loss는 없다. RLT 모듈만 학습했다(fp32 params, bf16 autocast).
- **compact forward**(계산만 바꿈, 수학적으로 동일):
  - RLinf 모듈은 절대 위치 encoding, key-padding mask, decoder causal mask를 쓴다. 그래서 key가 될 수 없는 masked 위치를 빼도 출력이 같다.
    - encoder: 유효 위치(원래 pos enc 유지) + RL token
    - decoder: p=0, 유효 p, p−1이 유효한 p
  - RLinf 전체 길이 forward와 비교한 결과(`vla_residual/rlt.py` `test_compact`):
    - fp32: loss 상대차 3e-6, z 상대차 1.1e-4
    - bf16: loss 상대차 1.6e-4, z 상대차 2.4e-3
  - 이렇게 하지 않으면 bs 16에서 OOM이 났다. 학습 속도는 0.23 s/step이다.
- **데이터**: T017 **train split 350 ep 전체** × 17 관측 = 5950개(성공 뒤 관측 포함).
  - val 75 ep(1275)는 early stop에만, test 75 ep(1275)는 곡선 보고에만 썼다.
- **RLinf 예제(VLA 동시 SFT)에서 바꾼 값**: 처음부터 RLT 모듈만, 짧게 학습하기 때문이다.
  - lr 2.5e-5 → **1e-4**, warmup 500 → 200, cosine min_lr 1e-5, total step 10000 → **4000**, bs 16
  - 그대로 둔 값: AdamW(0.9, 0.95), wd 1e-10, grad clip 1.0
- **early stop**: 200 step마다 val loss를 재고, patience 4로 best를 저장한다.
  - val loss가 끝까지 내려가서 step 상한(4000)에서 멈췄다. best = step 4000.
- **checkpoint**: `/workspace/stochrl_t042/stage1/rlt_ckpt.pt` (2.99 GB)
  - encoder + decoder fp32와 `z_stats`(train z_rl 평균/표준편차, n=5950)를 담았다.
  - 기록은 `/outputs/StochRL/t042/stage1/`(curve.jsonl, stage1.log, stage1_summary.json)에 있다.

### 1.2 복원 loss (masked MSE, 유효 token × 2048차원 평균)
| step | train | val | test |
|---|---|---|---|
| 200 | 0.892 | 0.408 | 0.406 |
| 400 | 0.328 | 0.297 | 0.296 |
| 800 | 0.216 | 0.230 | 0.229 |
| 1600 | 0.127 | 0.180 | 0.174 |
| 2400 | 0.087 | 0.157 | 0.150 |
| 3200 | 0.067 | 0.145 | 0.139 |
| **4000 (best)** | 0.058 | **0.142** | **0.136** |

- 기준선: 모든 token을 train 평균 token으로 예측하면 MSE는 val 0.792, test 0.792다.
  - RLT 복원은 이 오차의 18%다.
- train–val 간격(0.058 vs 0.142)이 있어 약간 과적합이다. val은 끝까지 조금씩 내려갔다.

### 1.3 선형 probe (T018 방식: train 표준화 + ridge fit, val로 alpha 선택, test 보고. AUROC는 같은 t 안의 쌍만 pool)
| 과제 (test) | n | 양성률 | **z_rl** | VLM17 평균 |
|---|---|---|---|---|
| 성공 예측 success_once, 관측 d<16 | 1200 | 0.55 | 0.862 | **0.914** |
| 같은 과제, 성공 전 관측만 | 795 | 0.32 | 0.706 | **0.800** |
| success_at_end 예측 | 1200 | 0.53 | 0.875 | **0.922** |
| **성공 flag 켜짐 판별**(성공 뒤 상태), d≥1 | 1200 | 0.37 | 0.986 | **0.996** |

- 선형으로는 z_rl이 모든 과제에서 VLM17 평균보다 못하다. 성공 전 관측의 성공 예측은 −0.09다.
- 성공 flag 판별은 둘 다 거의 완벽하다. 즉 성공 뒤 상태 정보는 z_rl에도 있다.
- residual MLP는 비선형이라 이 차이가 그대로 학습 결과로 이어진다고 볼 수는 없다. 그래도 사전 근거로는 E2 쪽이 유리하다.
- 결과 파일: `/outputs/StochRL/t042/probe/probe.json`

### 1.4 z_rl 분포 (분산 붕괴 아님 → [NEEDS-HUMAN] 아님)
| split | 차원별 std 중앙값(min) | ‖z‖ 평균 | 관측 간 std/‖z‖ | pairwise cos 평균 | 유효 rank(PR) | top-10 분산 |
|---|---|---|---|---|---|---|
| train | 1.20 (0.95) | 82.6 | 0.67 | 0.57 | 51.2 | 0.36 |
| val | 1.01 (0.72) | 76.6 | 0.61 | 0.63 | 30.1 | 0.49 |
| test | 1.04 (0.72) | 77.4 | 0.62 | 0.62 | 29.6 | 0.50 |

- 참고로 VLM17 평균의 유효 rank는 3.4다.
- train 통계로 표준화하면 val/test의 차원별 std는 약 0.85다(과적합 때문). ±5 clip에 걸리는 비율은 0이다.

## 2. 2단계 변경: GRPO residual
- **플래그 하나**: `vla_residual.rlt_ckpt` (기본 null = E2, `configs/env/vla_residual_putonplate.yaml`). train/eval env에 둘 다 준다.
  - `core.VLABase`가 같은 π0.5 forward의 `build_prefix_cache` 출력을 hook으로 잡는다.
  - 여기에 frozen RLT encoder만 돌려 z_rl을 얻는다. 추가 VLA forward는 없다.
  - z_rl은 train 통계로 표준화하고 ±5로 clip해 `states[:, :2048]`에 넣는다.
  - VLM17 feature(`self.feat`), base chunk, π0.5는 건드리지 않는다.
- encoder 계산 함수 `rlt.encode`는 1단계 오프라인 계산과 같다. encoder는 fp32 params + bf16 autocast다.
- 나머지(관측 2092차원, MLP, qpos 8, base chunk 35, t/16, α, 보상, lr, 27 epoch, eval held-out 128, eval seed 1000, seed)는 E2와 같다.
- **config diff** (`t042_config_diff.txt`): E2 run에 저장된 override와 T042 override를 각각 compose해 비교했다.
  - 다른 줄은 `rlt_ckpt`(train·eval), `log_path`, `experiment_name`뿐이다.
- 실행 도구
  - `vla_residual/run_t042.sh <seed>`: GPU 0 가드 후 `run.sh grpo <seed> env.{train,eval}.vla_residual.rlt_ckpt=<ckpt>`
  - `vla_residual/submit_t042.sh`: GPU 0 전용 순차 체인 + GO/STOP 관문
- **infra 수정**: ManiSkill asset 경로 `/workspace/stochrl_t016/maniskill_assets`가 2026-11-23 정리 때 지워졌다.
  - T016과 같은 HF dataset `RLinf/maniskill_assets@c23fc18`(81 MB)을 `/workspace/stochrl_t042/maniskill_assets`에 다시 받았다.
  - `run.sh`는 `VR_ASSETS` 경로로 symlink를 만든다(dangling link면 교체).

## 3. 검증 (`/outputs/StochRL/t042/val/units_t042.json`, `units_t042_c.json`, GPU 0)
batch 16, seed 0, 같은 residual 수열. 실행 순서는 E2 → RLT → E2b → RLTb다.

| 검사 | train (GRPO 설정, 16 결정) | eval (held-out, 6 결정) |
|---|---|---|
| A. RLT obs 앞 2048 = clip((z_raw−μ)/σ) = env.zrl, 나머지 44차원 = 같은 상태의 E2 obs, 내부 상태 불변 | 17/17 통과 | 7/7 통과 |
| B. 결정 0 base chunk · 나머지 44차원 · VLM17 feature · eid가 RLT = E2 (비트) | 통과 | 통과 |
| B. **base chunk 비트 동일 비율**: RLT vs E2b, RLTb vs E2b, RLT vs RLTb | **1.00, 1.00, 1.00** | **1.00, 1.00, 1.00** |
| B. RLT vs E2(첫 rollout) = E2 vs E2b(같은 조건 반복) | 0.941 = 0.941 | 0.893 = 0.893 |
| 결정당 wall (E2 / RLT) | 2.69 / 2.72 s | 2.57 / 2.57 s |

- base chunk는 E2와 비트 단위로 같다.
  - 첫 rollout만 다른 것은 T032와 똑같은 run 간 PhysX/π0.5 비결정성이다. E2끼리 반복해도 같은 크기로 다르다.
- **추가 시간**: encoder 2.2 ms/관측이다. 결정당 wall 차이는 측정 오차 수준(≤ 1%)이다.
- **C. env z_rl = 오프라인 z_rl**
  - C2(같은 T017 이미지를 env 경로 `VLABase.act`에 넣음, val 16 ep의 d=0): cos ≥ 0.999994, 상대차 ≤ 0.34%. 남은 차이는 bf16 batch 배치 차이다. → 코드 경로 일치.
  - C(env를 T017 eid로 reset, seed 0): cos ≥ 0.9977, 상대차 ≤ 6.8%. env reset 이미지가 T017 rgb[0]과 픽셀 0.1%에서 다르다(>16 차이 0.003%, 평균 |Δ| 0.003). 이 렌더링 차이가 원인이다.
  - z_rl은 작은 이미지 차이에도 몇 % 움직인다. 학습·평가는 모두 env 안에서 계산한 z_rl을 쓰므로 일관성 문제는 없다.
- **smoke** (`/outputs/StochRL/t042/smoke/`): `run_t042.sh 0` + 2 epoch, eval 32 episode.
  - Ray 전체 경로가 return code 0으로 끝났다. env 로그에 RLT encoder 로드와 `rlt_ckpt` train·eval이 찍혔다.
  - peak VRAM 18.8 GB(E0 smoke 17.0). held-out 32 once 0.75(2 epoch, 판단 근거 아님).

## 4. runs와 판정 (사전 등록)
| run_id | seed | 비교 대상 E2 (GPU 0) |
|---|---|---|
| t042-rlt-s0 | 0 | t022-grpo-s0 (0.742/0.625) |
| t042-rlt-s1 (GO일 때) | 1 | t030-grpo-s1 (0.820/0.758) |
| t042-rlt-s2 (GO일 때) | 2 | t030-grpo-s2 (0.695/0.602) |

- 체인은 `t042-rlt-s0`만 먼저 제출한다. s0가 끝나면 `/outputs/StochRL/t042/GO` 또는 `STOP`(L1이 만든다)을 기다린다.
  - GO → s1, s2를 1개씩 제출한다. STOP → 종료한다.
  - 로그: `/outputs/StochRL/t042/chain.log`
- **keep 기준**(L1 판정): s0의 **once ≥ 0.72 그리고 end ≥ 0.60**.
- 최종(3 seed): E2 평균 0.752/0.662와 비교한다. preservation·recovery·regression은 `analyze_t032.py` 방식(once·end, episode id 짝)으로 본다. 참고: E0 0.690/0.274.
- 다른 GPU가 잡히면 `run_t042.sh`가 REFUSE하고 `-rN`으로 다시 제출한다.

## 5. 예산 (상한 5.5 GPU-h)
| 항목 | GPU-h |
|---|---|
| 1단계 bench(OOM 1회 포함) | 0.10 |
| 1단계 추출 + 학습 + z 계산 (29.6분) | 0.49 |
| 검증 (asset 누락 실패 1회 포함) + C 재실행 | 0.12 |
| smoke (381 s + 기동) | 0.12 |
| **사전 사용 합** | **0.83** (가드에는 0.85로 넣음) |
| 본 run 3 × 추정 1.30 (E2 1.23–1.25 + encoder) | 3.90 |
| **합계 추정** | **4.75** |

- 가드: results.tsv의 `t042-*` gpu_h 합 + 0.85 + 1.30이 5.5를 넘으면 그 run을 SKIP한다.
