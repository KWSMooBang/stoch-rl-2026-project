# T057 1단계 — SAC(·CrossQ·DAgger) 붕괴 원인 진단

- 날짜 2026-12-03 / 브랜치 `exp/sac-diagnose`(`origin/exp/dist-progress` 64344fc에서 분기) / worktree `/workspace/StochRL/.claude/worktrees/sac-diagnose`
- T022 off-policy config 가져온 방법: 이 브랜치에 T022 코드(`vla_residual/configs/t022_{sac,crossq,dagger}.yaml`, `rlinf_ext.py`, `core.py`, `run.sh`)가 이미 그대로 들어 있다(exp/vla-residual 47a4d76 → 이후 브랜치들에 merge). 새 config는 `t022_sac.yaml`을 복사해 바꾼 `t057_sac.yaml`, `t057_sac_temp.yaml`이다. `run.sh`에 `VR_CFG`(config 선택)만 추가했다.
- GPU 측정은 모두 하네스 밖 GPU 2, `flock /outputs/StochRL/gpu2.lock` 안에서 했다(`vla_residual/diag_t057.sh`). 진단 run 5개 합계 2975 s = **0.83 GPU-h**.
- 원자료: `/outputs/StochRL/t057/diag/<name>/`(eval_episodes.jsonl, sac_diag.*.jsonl = actor 업데이트별 통계, rlinf_logs/tensorboard, replay/), `diag/*_replay_check.json`, `diag/dagger2_labels.json`.
- held-out은 시간 때문에 앞 **64개 id**(eval rollout_epoch 2)로 쟀다. 같은 64개 id의 T022 B0 = **0.609**.

## 0. 결론 (3줄)
1. **공통 경로 버그는 없다.** 학습 전 결정적 eval = 0.5625(64, B0와 59/64 일치), 행동 적용 코드가 on/off-policy에서 같다, replay (o,a,r,o′,done) 정렬 검사 2340/2340 통과.
2. **SAC·CrossQ의 anchor(1.0·‖tanh μ‖²)가 T022에서 한 번도 적용되지 않았다**(Ray가 actor 클래스 메서드를 driver 시점에 복사해서 worker의 monkey-patch가 가려짐). 그래서 critic이 Q≈0일 때 actor mean이 **64 업데이트 만에 |tanh μ| 0 → 0.7**로 움직였고 결정적 eval이 무너졌다.
3. **사람 가설(temperature)도 맞다 — σ 쪽.** α=1e-3에서는 엔트로피 항이 log σ를 **32 업데이트 만에 −2 → −0.4**로 밀어 train rollout이 망가진다. α=1e-4이면 같은 구간에서 −1.45 근처에 머문다. DAgger 붕괴는 경로 버그가 아니라 라벨(특권 expert의 큰 residual)을 student 입력으로 따라 할 수 없어서다.

## 1. 가설별 판정
| | 가설 | 판정 | 핵심 근거 |
|---|---|---|---|
| (a) | 공통 경로 버그(auto_reset, replay, 행동 적용, 관측 정렬) | **기각** | §2.1–2.3 |
| (b) | temperature·entropy | **확인 (σ 폭주의 원인)**, μ 붕괴의 원인은 아님 | §2.4: α 1e-3 → log σ −0.4(32 upd), α 1e-4 → −1.45(640 upd) |
| (c) | critic 과대추정·bootstrap | **주원인 아님(증폭 요인)** | actor 시작 시 Q≈0(q_data −0.006~0.004, critic loss 1e-3). 신호 없는 Q 위에서 actor가 움직였다. T022 q_pi 0.10 > q_data 0.087로 약한 과대추정 |
| (d) | DAgger 라벨 공간 | **공간 불일치 버그는 없음**. 다만 u 공간(atanh) MSE가 더 나쁜 목적함수이고, 근본 원인은 라벨을 입력으로 예측할 수 없는 것 | §2.5 |
| (e) | 기타: **anchor가 적용되지 않음** | **확인 (μ 붕괴의 원인)** | 마커·metric 부재, Ray 코드 위치(§2.4) |

## 2. 근거

### 2.1 0 업데이트 평가 (진단 `sac0`, T022 SAC config 그대로, `t057_entry.py`)
| 평가(held-out 64, 학습 전) | success_once | at_end | B0 같은 id | 승/패 vs B0 |
|---|---|---|---|---|
| 결정적(RLinf eval 경로 그대로) | **0.5625** | 0.547 | 0.609 | 2 / 5 |
| 확률적(같은 경로, rollout mode="train" = tanh(μ+σε), log σ −2) | 0.250 | 0.141 | 0.609 | 6 / 29 |
- 결정적 eval은 B0와 59/64 일치한다. 차이 7개는 PhysX/π0.5 비결정성 수준이다(T029 메모: 같은 조건 재실행에서도 결정 2%가 다름).
- **RLinf SAC eval은 mean을 쓴다**: `huggingface_worker.py:1043,1081`이 `mode="eval"`로 부르고, `mlp_policy.py` `_generate_actions`의 `mode == "eval"`이 `raw_action = action_mean`이다. 행동은 tanh(μ)다(`action_scale` 1, bias 0).
- 확률적 0.25는 T046 단계 1(μ=0, log σ −2 → train 성공 0.25)과 같다. 탐색 noise만으로 base가 깨지는 정도다.
- actor 마지막 층 0 초기화 확인: 첫 actor 업데이트에서 |tanh μ| = 0, log σ = −2.000(7차원 모두), log π = 4.33(`sac_diag` n=1).

### 2.2 행동 적용 (on-policy vs off-policy)
- 같은 u_raw에 대해 on-policy(PPO/GRPO/DAgger)는 policy가 u_raw를 내고 env가 `s = tanh(u)`를 한다. SAC/CrossQ는 policy가 `tanh(u_raw)·1 + 0`을 내고 env가 `s = clip(·, −1, 1)`을 한다. 결과는 둘 다 tanh(u_raw)다. **이중 squash는 없다**(clip은 [−1,1] 안에서 항등).
  - 코드 위치: `vla_residual/core.py` `chunk_step`의 `s = torch.tanh(u) if self.squash == "tanh" else u.clamp(-1, 1)`, `delta = self.alpha * s`(그 뒤 공통). `mlp_policy.py` `_generate_actions`(`action_normalized = tanh(raw_action)`)
- α(위치 0.02, 회전 0.1, 그리퍼 2.0) 적용 위치는 env 한 곳이다. 7번째 차원(그리퍼)도 같은 식이다.
- RLinf `prepare_actions`(policy_setup `panda-ee-dpos`)는 passthrough다(`rlinf/envs/action_utils.py` `prepare_actions_for_maniskill`: `"panda" in policy → return raw_chunk_actions`).
- replay에 저장된 action은 forward_inputs action과 같다(아래 C5). |a| 최대 0.9975(tanh 공간)다.

### 2.3 replay 정렬 (`t057_replay_check.py`, `sac0` replay 40 trajectory = 2560 transition)
RLinf `_flatten_trajectory`처럼 done 플래그의 첫 경계 행을 버리고 비교했다.
| 검사 | 결과 |
|---|---|
| C1 non-done: o′[t] == o[t+1] (같은 trajectory, epoch 경계 포함) | **2340/2340 bitwise 일치** |
| C2 결정 시계: dec(o′) = dec(o)+1 | 2528/2560. 실패 32개 = 설계된 eval 중단 전이(아래) |
| C3 done 뒤 첫 관측이 새 episode(dec 0, base chunk 변경) | 156/188. 실패 32개 = 같은 중단 전이(reset → reset이라 qpos가 같음) |
| C4 r=1 ⇔ terminated, truncation은 dec 16 또는 중단에서만 | 0 실패(term 35, trunc@16 122, 중단 32) |
| C5 저장 action == forward_inputs action | 0 실패 |
- 중단 전이: eval이 공유 scene을 쓴 뒤 첫 train step에서 32개가 (o, a, r=0, o′=o, truncated)로 기록된다(`core.py _interrupted`). truncation이라 standard bootstrap은 Q(o)로 자기 자신을 bootstrap한다. eval 1회에 32개(버퍼 2만 중 0.16%)라 영향은 작다. 버그는 아니지만 기록해 둔다.
- **reset 직후 stale 관측 없음**: done 행 다음 관측은 dec 0이고 base chunk가 새 episode 것이다(C3, 중단 행 제외).

### 2.4 SAC 내부와 temperature (`sac_diag` = actor 업데이트마다 replay batch 512개의 통계, tensorboard)
**(e) anchor 미적용의 증거와 원인**
- T022 `t022-sac-s0` tensorboard에 `train/actor/vr_anchor`가 없다. patch가 돌았다면 `forward_actor` metrics → `actor/vr_anchor`로 기록됐어야 한다. 기록된 actor 지표는 entropy, grad_norm, lr, q_pi, q_value_0/1뿐이다.
- 이번 진단에서 patch 함수 첫 호출 때 마커 파일을 쓰게 했다. `anchor_class_hit.*`는 한 번도 생기지 않았다. 같은 process의 `MLPPolicy.sac_forward` patch는 돌았다(`sac_forward_grad.*` 있음).
- 원인: Ray 2.60 `ray/actor.py` `_make_actor` → `_inject_tracing_into_class(Class)`(`ray/util/tracing/tracing_helper.py` 540–600행). 이 함수가 상속된 메서드까지 모두 래퍼로 감싸 actor 클래스 자체에 `setattr`한다. driver에서 `ray.remote` 할 때 일어나고, 그 클래스가 값으로 직렬화된다. 그 뒤 worker의 `register()`가 `EmbodiedSACFSDPPolicy.forward_actor`를 바꿔도 actor 클래스의 사본이 앞선다. T035 메모(“actor 클래스 메서드 patch가 조용히 안 먹는다”)와 같은 원인이다.
- 결과: T022 SAC·CrossQ(같은 worker 클래스)는 **anchor 없이** 학습됐다. T022 smoke에서 anchor 0.1 → 1.0으로 바꾼 것도 효과가 없었다.

**μ와 σ의 업데이트별 변화** (64 업데이트 = 1 epoch; 각 행 = 해당 업데이트의 batch 평균)
| 진단 run | 설정 | 업데이트 | 평균 \|tanh μ\| (7차원 평균) | log σ (평균) | log π | 결정적 held-out 64 (40 epoch 뒤) |
|---|---|---|---|---|---|---|
| `sac0` | T022 그대로(anchor 미적용, α 1e-3 auto, target −7) | 1 / 64 / 640 | 0 / **0.60** / 0.55 | −2.0 / **−0.60** / −0.57 | 4.33 / 0.14 / −0.15 | **0.047** (0승 36패) |
| `smoke_sacfix` | anchor 적용(모델 쪽) | 1 / 32 / 640 | 0 / 0.005 / 0.004 | −2.0 / **−0.58** / −0.42 | 4.26 / −3.19 / −4.25 | 0.484 (3승 11패) |
| `smoke_sac_temp` | anchor + **α 고정 1e-4** | 1 / 64 / 640 | 0 / 0.007 / 0.005 | −2.0 / −1.76 / **−1.47** | 4.21 / 2.78 / 0.86 | 0.500 (4승 11패) |
| `smoke_sac_cap` | anchor + **log σ 상한 −1.5** (α 1e-3 auto) | 1 / 64 / 640 | 0 / 0.008 / 0.006 | −2.0 / −1.65 / −1.50(상한) | 4.17 / 1.70 / 0.91 | **0.594** (5승 6패) |
- 모두 같은 일정이다. critic-only 30 epoch 뒤 actor 10 epoch(640 업데이트), 그 뒤 held-out 64(B0 0.609).
- **μ 붕괴 = anchor 미적용**: anchor가 없으면 1 epoch 만에 |tanh μ|가 0.60이 된다. 위치로는 sim step마다 0.012 m(결정당 5 step), 그리퍼로는 ±1.2다. anchor가 있으면 0.01 근처에 머문다.
- **σ 폭주 = 엔트로피 항(temperature)**: anchor가 있어도 α=1e-3이면 log σ가 32 업데이트 만에 −0.58이 된다. 이때 tanh 뒤 |s| 평균은 0.45다(T046: log σ −1.5에서도 train 성공 0.16). α를 1e-4로 내리면 640 업데이트 뒤 −1.47이다.
  - critic이 거의 평평해서(Q≈0) actor loss의 σ 기울기는 −α·∂log π/∂σ가 지배한다. Adam은 기울기 크기를 정규화하므로 α=1e-3처럼 작은 항도 매 step 거의 lr 크기로 σ를 키운다. α=1e-4에서는 Q 기울기 noise가 상대적으로 커져 drift가 느려진다.
  - 상한 −1.5를 두면 log σ가 바로 상한에 붙는다(엔트로피 쪽 압력이 계속 있다는 증거).
- **α auto-tune의 실제 움직임**(T022 log): 1e-3 → 0.98e-3(epoch 30) → 0.68e-3(49) → 0.27e-3(129) → 0.14e-3(229). target −7보다 entropy가 높아 α는 줄지만 너무 느리다. σ는 첫 epoch 안에 이미 폭주한다.
- **target entropy −7 vs 초기 entropy**: 실측 초기 log π = 4.2–4.3이므로 entropy는 약 −4.3이다(σ = e^−2 = 0.135. 명세의 “σ≈0.22, −0.7”은 이 config 값과 다르다). target −7 < −4.3이라 auto-tune은 α를 줄이는 방향이다. **α가 σ를 키운 것이지, α가 커진 것이 아니다.**
  - backup에도 −α·log π′가 들어가 Q가 음수로 치우친다(q_data −0.03~−0.05, 보상은 ≥ 0). entropy 항 크기 α·|log π| ≈ 4e-3/결정은 성공 보상률(≈0.02/결정)의 약 1/5이다.
- train rollout 성공률(actor 시작 전 → 시작 뒤 60 s 이후, 표본이 작음): sac0 0.28 → 0.13(8), sacfix 0.33 → 0.00(20), sac_temp 0.31 → 0.00(15), sac_cap 0.36 → 0.17(23). T022 본 run: 처음 100 ep 0.30 → 그 뒤 0.02–0.11.

**(c) critic**: actor 시작(epoch 29) 때 q_data는 −0.006~0.004(sac0)이고 critic loss는 ~1e-3이다. 성공 전이가 30여 개뿐이라 critic이 아직 아무것도 배우지 못한 상태다. actor는 이 noise Q의 기울기를 따라간다. T022 본 run의 q_pi 0.10 > q_data 0.087은 약한 과대추정이다. 하지만 위 smoke들이 보이듯 anchor와 σ만 잡으면 같은 critic으로도 붕괴가 사라진다. 그래서 주원인이 아니라 증폭 요인으로 판정한다.

### 2.5 DAgger (진단 `dagger2`: T022 DAgger config, 2 epoch = 16 업데이트, held-out 64, replay 저장)
- 학습 전 student = actor mean 0 → u=0 → s = tanh(0) = 0이다. SAC 결정적 경로와 같은 residual 0, 즉 B0다(위 0.5625 측정과 같은 env 경로).
- **2 epoch 뒤 held-out 0.016**(1/64, 0승 38패). T022 본 run의 첫 eval(16 epoch) 0.109보다도 낮다.
- 라벨 공간: `expert_u` = atanh(clip((a_exp − mean_k a_base)/α, ±0.995))(`core.py residual_label`, squash tanh). 즉 u 공간이다. student 출력 μ도 u 공간이고 env가 tanh를 한다. RLinf DAgger loss는 MSE(μ, label)이다(`mlp_policy.py sft_forward`).
  - 비교 공간은 일치하므로 **불일치 버그는 없다.**
  - β=1일 때 이 라벨이 env를 통과해 train 성공 0.83(T022 epoch 0)을 낸다. 라벨 → 행동 경로도 정상이다.
- 패치 0001(T021): `F.mse_loss(..., reduction="none")` → `.mean()`. RLinf DAgger worker는 `forward_actor`의 반환값에 `.backward()`·`.item()`을 바로 부른다. 평균 MSE는 표준 loss이고 mask·가중이 쓰이는 곳이 없다. **영향 없음.**
- 라벨 통계(1024 결정, `dagger2_labels.json`): 라벨이 작은 보정이 아니다.
  - z 차원: s 평균 −0.29, 표준편차 0.58, 19%가 |s| ≥ 0.99(u ≈ ±3)
  - 그리퍼: 표준편차 0.43, 24%가 뒤집기(|s| > 0.5)
  - x, y, roll, yaw: s 표준편차 0.21–0.26
- student 입력(states 2092)으로 라벨을 얼마나 예측할 수 있는지(student와 같은 3×256 MLP, 80/20 분할):
  | 적합 공간 | held-out MSE(s) | R²(s) x / y / z / roll / pitch / yaw / grip | 그리퍼 뒤집기 일치 | 예측 뒤집기율(라벨 0.244) |
  |---|---|---|---|---|
  | u(atanh, RLinf DAgger loss) | 0.051 | 0.01 / 0.10 / 0.76 / −1.5 / 0.57 / −0.30 / 0.50 | 0.873 | 0.322 |
  | s(tanh 공간) | **0.033** | 0.36 / 0.27 / 0.80 / −0.12 / 0.64 / 0.39 / 0.71 | **0.922** | 0.215 |
  - u 공간 MSE는 포화 라벨(±3)에 끌려 과하게 뒤집는다. s 공간 적합이 모든 차원에서 낫다.
  - 그래도 s 공간에서조차 그리퍼 결정의 8%가 틀린다(16 결정 episode마다 1개 이상). x, y의 R²는 0.3 안팎이다.
  - expert는 물체·접시 pose(특권)로 base를 사실상 덮어쓰는데, student는 VLM 평균 feature만 본다. 큰 보정을 부정확하게 흉내 내면 residual 0(B0)보다 나쁘다.
- 판정: DAgger 붕괴는 경로 버그가 아니다.
  - 라벨 공간 선택(u 공간 MSE)은 개선 여지가 있다.
  - 근본 원인은 정보 격차와 라벨 크기다. “고칠 라벨 버그”가 없으므로 2단계 DAgger run은 우선순위·예산상 SKIP한다(§2단계 계획 참고).

## 3. 고친 것
1. **anchor를 모델 쪽으로 옮김**(`rlinf_ext.py`):
   - 방식: `MLPPolicy.sac_q_forward`·`crossq_q_forward`를 module 수준에서 patch한다. `detach_encoder=True`로 불릴 때만(= `forward_actor`만) Q − λ·‖tanh μ‖²를 돌려준다. 이렇게 하면 actor loss α log π − min Q에 +λ‖tanh μ‖²가 정확히 더해진다. critic 경로는 그대로다.
   - config: `actor.model.vr_anchor`. 옛 `algorithm.vr_anchor`는 0으로 둔다.
   - 검증: 마커 `anchor_model_hit.*`가 생겼다. μ는 0.005–0.01로 유지됐다(위 표).
2. **log σ 상한 옵션** `actor.model.vr_init.logstd_range`(stock (−5, 2)).
3. 진단 도구:
   - `t057_entry.py`: 학습 전 det/stoch eval
   - `VR_EVAL_MODE_FILE`, `VR_DIAG`(sac_diag.jsonl), 마커
   - `t057_replay_check.py`, `t057_dagger_labels.py`, `t057_evals.py`, `t057_tb*.py`

smoke(짧은 학습 + held-out, 위 표): T022 그대로는 0.047, anchor + σ 상한은 0.594(B0 0.609, 5승 6패)다. **붕괴가 사라졌다.** anchor만 고친 것은 0.484, anchor + α 1e-4는 0.500이다.
