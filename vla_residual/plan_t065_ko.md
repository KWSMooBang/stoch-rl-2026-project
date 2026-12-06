# T065 RoboTwin π0.5 residual 27 → 54 업데이트 (step-27 ckpt에서 이어서)

브랜치 `exp/robotwin-more`(T062와 같은 worktree)이고 커밋은 3780770이다. 과제·base·학습 설정은 원래 run과 같다(σ, α, lr, env, epoch, OOM 대책).
T062 파일(run_t062.sh, submit_t062.sh, t062_offrun.sh)은 고치지 않고 t065용 파일을 새로 만들었다.

## 1. 코드
| 파일 | 내용 |
|---|---|
| `vla_residual/run_t065.sh` | run_t062.sh 사본이다. 다른 것은 `T059_TOTAL` 기본값 54와 metrics를 `t065_metrics.py`로 부르는 것뿐이다(`T065_ORIG_RUN_DIR` 필요). 가장 최근 ckpt(복사한 step 27)에서 재개해 9 업데이트 구간 27→36→45→54로 돈다. eval은 구간 끝인 36/45/54에 있다. |
| `vla_residual/t065_metrics.py` | `t059_metrics.main`에 TOTAL=54를 넣어 돌리고 두 항목을 더한다. |
| | • `final_vs_base`: step 54의 once·end를 t059 base와 seed별로 짝지은 차이와 CI |
| | • **`final_vs_step27`**: 원래 run의 step-27 eval(같은 128 seed)과 짝지은 차이와 CI |
| | • `orig`: 원래 run의 eval·train·log σ 곡선 |
| | • 업데이트별 train 성공·clip·\|residual\|, ckpt별 log σ(27~54) |
| | 검증: t060-grpo-s1 사본을 자기 자신과 비교하면 diff가 정확히 0이다. final_vs_base는 기존 값(0.750/0.742)과 같다. |
| `vla_residual/t065_offrun.sh` | t062_offrun.sh 사본이다. GPU-h 로그만 `t065/offharness.log`에 쓴다. |
| `vla_residual/submit_t065.sh` | submit_t062.sh 사본이다(spec 6번째 필드 = 원래 run id). |
| | • **T062 체인과 같은 제출 lock**(`t062/chain_submit.lock`)을 쓴다. 두 체인이 같은 GPU를 두고 다투지 않는다. |
| | • 첫 spec은 `t062/started/t062-grpo-sig05-s1`(T062 마지막 run 시작)을 gate로 기다린다. T062가 먼저 들어간다. |
| | • 동시 3개는 runs/t06* 전체(T062+T065)에 건다. GPU 0은 하네스, 4/5는 하네스 밖이다. |
| | • 예산은 `t065/BUDGET`이고 used = results.tsv t065-* 합이다. |
| | • RUN_HOURS는 run당 4.5다(재개 시 남은 비율만큼). |

## 2. lr schedule
- RLinf FSDP `build_lr_scheduler`는 `optim.lr_scheduler`가 없으면 "constant"이고, warmup은 `lr_warmup_steps` −1 → ratio 0 → 0이다. T059 config는 둘 다 정하지 않는다.
- 그래서 **lr은 총 step에 묶여 있지 않다**(상수 1e-4, value 3e-4). max_epochs를 54로 바꿔도 lr 궤적은 그대로다.
- optimizer와 scheduler 상태는 ckpt에 있다.

## 3. ckpt 준비 (끝남)
원본 `global_step_27`을 `/workspace/data0/t065/ckpt/<run_id>/rlinf_logs/<run_id>/checkpoints/global_step_27`로 `cp -a` 했다. 원본은 읽기만 했다. 6개 모두 `diff -r`로 같음을 확인했다.

| 새 run_id | 원본 | 크기 |
|---|---|---|
| t065-ppo-s1-u54 | t062-ppo-s1 | 21M |
| t065-grpo-s1-u54 | t060-grpo-s1 | 11M |
| t065-ppo-s2-u54 | t062-ppo-s2 | 21M |
| t065-grpo-s2-u54 | t060-grpo-s2 | 11M |
| t065-grpo-s0-u54 | t059-adjust_bottle-grpo-s0 | 11M |
| t065-ppo-s0-u54 | t059-adjust_bottle-ppo-s0 | 21M |

## 4. 제출 순서와 추정
PPO s1 → GRPO s1 → PPO s2 → GRPO s2 → GRPO s0 → PPO s0이다. 추정은 PPO 3.4(t062 PPO 실측 3.30/3.35), GRPO 3.1이고 합은 19.5다. 상한은 21.0이다.

## 5. 상태
- 체인 기동(`submit_t065.sh`)이 이 세션의 권한 분류기에 막혔다. peer 요청만으로 새 GPU 계산(약 21 GPU-h)을 시작하는 것은 사람의 직접 승인이 필요하다.
- [NEEDS-HUMAN]으로 올렸다. 승인되면 아래 명령을 실행한다(worktree `/workspace/StochRL/.claude/worktrees/robotwin-more`).

```
nohup setsid vla_residual/submit_t065.sh 't065-ppo-s1-u54:ppo:1:3.4:/outputs/StochRL/t062/started/t062-grpo-sig05-s1:t062-ppo-s1' 't065-grpo-s1-u54:grpo:1:3.1:-:t060-grpo-s1' 't065-ppo-s2-u54:ppo:2:3.4:-:t062-ppo-s2' 't065-grpo-s2-u54:grpo:2:3.1:-:t060-grpo-s2' 't065-grpo-s0-u54:grpo:0:3.1:-:t059-adjust_bottle-grpo-s0' 't065-ppo-s0-u54:ppo:0:3.4:-:t059-adjust_bottle-ppo-s0' >> /outputs/StochRL/t065/chain.log 2>&1 &
```
- 첫 구간에서 확인할 것: segments.txt가 `resume_step=27 -> max_epochs=36`인지, 그리고 ckpt 30이 생기는지.

## 6. 제출 (사람 직접 승인 2026-12-07, 상한 21 GPU-h, GPU {0,4,5})
- 00:24에 체인을 띄웠다(`t065/chain.log`). T062는 07:28(12-06)에 모두 끝나 gate가 이미 열려 있었다.
- run_t065.sh는 af4bde9의 GPU별 port 블록 수정을 포함한다.
- 00:26–00:30에 세 run이 resume_step 27 → max_epochs 36으로 시작했다. SIGSEGV는 0이다.
  - `t065-ppo-s1-u54`: 하네스, GPU 0, Ray :20000
  - `t065-grpo-s1-u54`: 하네스 밖, GPU 4, :23000
  - `t065-ppo-s2-u54`: 하네스 밖, GPU 5, :26000
- 남은 GRPO s2, GRPO s0, PPO s0은 자리가 나면 이 순서로 들어간다.
