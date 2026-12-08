# T068-oft-seeds 계획 (2026-12-08)

## 목적
T061 OpenVLA-OFT place_container_plate GRPO residual(seed 0: held-out once 0.719 / end 0.383, base 0.625 / 0.438,
once +0.094 [+0.016, +0.172])을 seed 1·2로 다시 돌려 3 seed로 맞춘다. "결정적 base(OFT argmax)에서는 residual
noise가 유일한 탐색원인데도 once가 개선된다"는 주장을 3 seed 평균·CI로 확인한다. handover_block은 하지 않는다.

## runs
| run | seed | 스크립트 | GPU | RUN_HOURS | 추정 GPU-h |
|---|---|---|---|---|---|
| t068-oft-pcp-grpo-s1 | 1 | run_t068.sh (= run_t061b.sh + GPU 2 가드·포트 블록) | 2 | 5.0 | 3.0 |
| t068-oft-pcp-grpo-s2 | 2 | 같음 | 2 | 5.0 | 3.0 |

- 추정: seed 0의 run_t061b 구간(r3)이 21 업데이트(eval 3번 포함)에 2.33 h → 27 업데이트 ≈ 3.0 h.
  명세의 "run당 약 2.6"보다 조금 크다. 상한 6.5 = smoke(~0.3) + 3.0 + 3.0 + 여유 0.2로 빠듯하다.
  체인은 매 piece 전에 `used(results.tsv t068-*) + 3.0×(27−ckpt)/27 + 0.1 > 6.5`면 SKIP하고 `t068/SKIPPED`에 적는다.

## 설정 (seed 0 run과 같게, seed만 바꾼다)
- 과제 place_container_plate (demo_randomized, DR), base RLinf OpenVLA-OFT RoboTwin SFT (rt_core RT_POLICY=oft),
  GRPO residual, sparse 보상, config `t061_grpo.yaml` 그대로.
- log σ −1.5 (config 기본값; seed 0도 chain spec에 log σ를 안 줬다), α = `t061_alpha_place_container_plate.txt`
  (0.1 × q90, 그리퍼 0.5) 그대로.
- 27 업데이트 × 64 episode, env 2개 (학습 2×32 epoch, GRPO 그룹 8 = 한 seed의 4 epoch × 2 env), eval 2×64 = held-out 128을
  업데이트 9/18/27에 (t061_train.py).
- run_t061b 방식 OOM 대책 그대로: 3 업데이트마다 ckpt + Ray/RLinf 재시작, RT_CLEAR_CACHE_FREQ=1, Ray tmp는 data0
  (`/workspace/data0/t068/r`), ckpt `/workspace/data0/t068/ckpt/<run>`.

### overrides diff (seed 0 r3 seg1 vs t068 smoke seg1)
`t059_overrides_seg1.txt`의 task/algo/seed/cfg 4줄을 뺀 diff — 다른 것은 GPU 배치, 로그 경로·이름, seed,
resume/max_epochs(smoke 전용)과 smoke의 `env.eval.rollout_epoch=1`뿐이다. α, max_decisions 6, eval seed 1000 등은 같다.
```
< +cluster.component_placement={actor:0,env:0,rollout:0}      > {actor:2,env:2,rollout:2}
< runner.logger.log_path=/workspace/data0/t061/ckpt/...       > /workspace/data0/t068/ckpt_smoke/...
< runner.logger.experiment_name=t061-place_container_plate-grpo-s0   > t068-smoke-s1b
< actor.seed=0 / env.train.seed=0                             > actor.seed=1 / env.train.seed=1
< runner.resume_dir=.../global_step_6, runner.max_epochs=9    > runner.max_epochs=1, env.eval.rollout_epoch=1 (smoke만)
```
본 run은 chain이 추가 override 없이 `run_t068.sh place_container_plate grpo <seed>`로 돌린다(seed 0 r3 cmd와 같은 형태).
RLinf 패치 diff(`rlinf_patch.diff`)는 seed 0 r3와 바이트 단위로 같다.

### seed 0 run과 다른 점 (이유)
1. **GPU 2, 포트 블록 29000** (사람 지시 2026-12-08, 동시 실행 대비 af4bde9). Ray 포트·gloo 포트만 바뀌고 학습 계산과 무관.
2. **seed 0의 업데이트 1–6은 run_t061.sh(9-업데이트 구간, clear_cache_freq 8)**로 돌았고 7–27만 run_t061b였다.
   t068은 처음부터 run_t061b 방식(3-업데이트 구간, clear_cache_freq 1)이다. clear_cache는 renderer 캐시만 비우고
   이미지·결과는 같다(T058). 구간 경계에서 RT_RESUME_STEP으로 학습 seed가 다시 뽑히는 지점이 seed 0은 6·9·12…,
   t068은 3·6·9…로 다르다. 결과 비교에는 영향이 작다고 보지만 차이로 적어 둔다.
3. 잔차 탐색 noise는 seed와 무관하게 비결정적(T067: rt_core seed 흐름과 별개)이라 같은 seed라도 재현은 안 된다.
   seed 1·2는 학습 group seed 흐름(env.train.seed)과 actor 초기화(actor.seed)가 다르다.
4. 코드: 브랜치 exp/oft-seeds = origin/exp/robotwin-oft(4695f9d) + af4bde9의 rlinf_ext `VR_PORT_RANGE` 패치만.
   (cherry-pick이 rename 감지로 run_t061.sh / run_t061b.sh도 고쳤기에 되돌렸다. 기존 스크립트는 그대로.)
   RLinf submodule은 같은 커밋 b665e18, rlinf_algos 패치 적용 후 diff가 seed 0과 같은지 확인(아래).

## GPU·실행
- **GPU 2만** 쓴다 (GPU 3 금지, GPU 0·1은 T069). 하네스는 가장 낮은 빈 GPU를 주므로 하네스 밖 실행:
  `t068_offrun.sh <run_id> 2 <cmd>` — `/outputs/StochRL/gpu2.lock`과 하네스 `/queue/locks/<GPU2 uuid>.lock`을 run
  내내 잡고(non-blocking), lock 안에서 GPU 2 < 1000 MiB를 다시 확인. runs/<id>/{STATUS,gpus,meta.txt(offharness=1),
  .alive,…}와 results.tsv 한 줄을 하네스와 같은 형식으로 남긴다. GPU-h는 `t068/offharness.log`에도.
- 체인 `submit_t068.sh` (s1 → s2, 동시에 1개, 로그 `/outputs/StochRL/t068/chain.log`):
  - GPU 2를 못 잡으면(offrun exit 75) 10분 간격 재시도, 2시간 넘으면 chain.log에 `[NEEDS-HUMAN]` 한 줄 +
    `t068/NEEDS_HUMAN` 파일, 계속 대기.
  - 실패 시 `<base>-rN`으로 ckpt 자동 재개, run당 실패 5회 또는 새 ckpt 없는 연속 실패 2회면 정지(`t068/GAVE_UP`).
  - 어떤 경우든 마지막 줄은 `chain done`(정지 시 `chain done (stopped after give-up …; GPU 2 released)`) → T069가
    이어서 GPU 2를 쓴다.
- 포트: GPU 2 블록 29000–31999 (Ray head 29000–29007, worker 29100–30499, gloo 30500–31999). `ss`가 없어
  `/proc/net/tcp{,6}` LISTEN을 확인 → 29000–31999 사용 중인 포트 없음 (2026-12-08 21:1x).

## smoke (1 업데이트, GPU 2, seed 1)
- `t068-smoke-s1`: 실패 — worktree의 RLinf submodule이 비어 있었다(`No module named 'rlinf'`, 0.01 GPU-h).
  `git submodule update --init third_party/RLinf`(b665e18) 후 다시.
- `t068-smoke-s1b` (`T068_TOTAL=1`, ckpt는 별도 `/workspace/data0/t068/ckpt_smoke`, `env.eval.rollout_epoch=1`):
  **rc 0**, STATUS done, ckpt 0 → 1, 학습 64 episode(once 0.453; seed 0 업데이트 1은 0.438), eval 2 episode,
  6분, 0.10 GPU-h.
- **피크 VRAM 21,532 MiB** (GPU 2 전체, 5초 간격) — seed 0 r3 피크 21,802 MiB와 비슷하다(24 GB 상한 안).
- **포트**: Ray head 29000, node manager·object manager 29001/29002, dashboard agent 29005/29006, worker 30000(29100–30499 안).
  gloo는 로그에 안 남아 직접 확인: `VR_PORT_RANGE=30500-31999`에서 `Cluster.find_free_port` 200번 → 30503–31996, 모두 블록 안.
- `curobo` 없음 traceback은 RoboTwin planner의 선택적 import로 seed 0 로그에도 21번 있다(무해).

## 분석 (`vla_residual/t068_summary.py`, 두 run이 끝난 뒤 L1이 실행)
`/workspace/data0/t058/venv/bin/python vla_residual/t068_summary.py` → `/outputs/StochRL/t068/summary.json`, `summary_ko.md`
- seed별 once·end (9/18/27), base 대비 짝지은 차이와 episode bootstrap 95% CI, win/loss.
- 3 seed 평균: 2단계 bootstrap (seed 복원추출 → episode 복원추출). 세 run 모두 같은 128 held-out 장면에서 평가되므로
  episode 추출은 replicate마다 한 번 뽑아 모든 seed에 같이 쓴다(교차 설계, 주 CI). 각 seed 안에서 따로 뽑는 nested
  CI는 장면 분산을 과소평가한다(같은 run 3개를 넣으면 한 run의 CI보다 좁아짐을 확인) → 참고용으로만 같이 적는다.
- 학습 중 성공률(업데이트별 64), 신호 있는 그룹 비율(그룹 8개 중 success_once가 섞인 그룹).
- 검증: seed 0만 넣으면 0.719 / 0.383, once +0.094 [+0.016, +0.172], step 9 0.711/0.469, step 18 0.680/0.398 —
  T061 metrics.json·보고 수치와 같다. 학습 once 곡선도 metrics.json과 같고, 모든 업데이트가 8 그룹 × 8 episode.
  seed 0 신호 그룹 비율 평균 0.778, 학습 once 평균 0.520.

## 예산
상한 6.5 GPU-h (`/outputs/StochRL/t068/BUDGET`). smoke: 실패 1회(t068-smoke-s1, RLinf submodule 미초기화, 0.005 h) +
t068-smoke-s1b (0.10). 사용 0.11 GPU-h.
