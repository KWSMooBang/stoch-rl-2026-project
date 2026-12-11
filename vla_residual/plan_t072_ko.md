# T072 OFT RoboTwin GRPO 27 → 30 업데이트 이어 학습 (plan)

사람 지시(2026-12-11): 보고서의 RoboTwin 학습량을 30 업데이트로 통일한다. 이 task는 OpenVLA-OFT base run 4개를
원래 step-27 checkpoint에서 30까지 이어 학습하고 업데이트 30에 held-out 128을 평가한다.

## run
| run_id | task | seed | 시작 checkpoint (읽기만) | 추가 override |
|---|---|---|---|---|
| t072-oft-pcp-grpo-s0-u30 | place_container_plate | 0 | /workspace/data0/t061/ckpt/t061-place_container_plate-grpo-s0/rlinf_logs/t061-place_container_plate-grpo-s0/checkpoints/global_step_27 | – |
| t072-oft-pcp-grpo-s1-u30 | place_container_plate | 1 | /workspace/data0/t068/ckpt/t068-oft-pcp-grpo-s1/rlinf_logs/t068-oft-pcp-grpo-s1/checkpoints/global_step_27 | – |
| t072-oft-pcp-grpo-s2-u30 | place_container_plate | 2 | /workspace/data0/t068/ckpt/t068-oft-pcp-grpo-s2/rlinf_logs/t068-oft-pcp-grpo-s2/checkpoints/global_step_27 | – |
| t072-oft-hb-grpo-s0-u30 | handover_block | 0 | /workspace/data0/t061/ckpt/t061-handover_block-grpo-s0/rlinf_logs/t061-handover_block-grpo-s0/checkpoints/global_step_27 | actor.model.vr_init.init_logstd=-2.5 |

순서는 pcp s0 → s1 → s2 → handover이고 한 번에 하나씩, GPU 4에서만 돌린다.

## 코드 (브랜치 exp/u30-oft, origin/exp/oft-seeds 86a3a98에서 분기, 기존 스크립트는 고치지 않음)
- `run_t072.sh` = run_t068.sh(= run_t061b + 포트 블록) 복사본. 학습 설정은 같다(3 업데이트마다 Ray/RLinf 재시작, clear_cache 1, eval 128). 다른 점:
  - GPU 가드 {4}, VR_ALLOWED_GPUS=4, 포트 블록 23000(af4bde9 표: Ray 23000–23007, worker 23100–24499, gloo 24500–25999).
  - TOTAL 30, ckpt `/workspace/data0/t072/ckpt/<run_id>`, Ray temp `/workspace/data0/t072/r`.
  - `T072_INIT_CKPT` = 원래 run의 global_step_27. 자기 ckpt 폴더가 비어 있으면 거기서 `runner.resume_dir`로 재개한다(RLinf는 resume_dir을 읽기만 하고 새 ckpt는 log_path 아래에 쓴다). RT_RESUME_STEP=27이므로 train seed·noise stream은 원래 run이 28–30을 돌았을 때와 같다.
  - t061_train.py: eval은 9의 배수와 T061_GLOBAL_TOTAL(=30)에서만 하므로 이 segment에서는 30에서만 eval한다.
- `t072_offrun.sh` = t068_offrun.sh(허용 GPU {4}): gpu4.lock + 하네스 `/queue/locks/<uuid>.lock`, 사용량 < 1000 MiB 확인, runs/<id> 기록, results.tsv 한 줄.
- `submit_t072.sh` = submit_t068.sh 방식. GPU가 바쁘면 10분 간격으로 기다리고 2시간이 넘으면 [NEEDS-HUMAN]을 남긴다. 실패하면 -rN으로 재개하고, 실패 5회이거나 연속 2회 진행이 없으면 포기한다. 상한은 `/outputs/StochRL/t072/BUDGET`(3.0 GPU-h, smoke 포함), 로그는 `/outputs/StochRL/t072/chain.log`이고 마지막 줄은 정확히 `chain done`.
- `t072_summary.py`: t068_summary.py를 import해서 원래 run(1–27, eval 9/18/27)과 이어 학습(28–30, eval 30)을 lineage로 묶는다. 출력은 `/outputs/StochRL/t072/summary.json`, `summary_ko.md`.

## overrides diff (원래 run의 마지막 segment 대비)
smoke(t072-smoke-s1, segment 1)과 t068-oft-pcp-grpo-s1 segment 9를 비교하면 다른 줄은 아래뿐이다. 학습 설정 키는 모두 같다.
```
< +cluster.component_placement={actor:2,env:2,rollout:2}
< runner.logger.log_path=/workspace/data0/t068/ckpt/t068-oft-pcp-grpo-s1/rlinf_logs
< runner.logger.experiment_name=t068-oft-pcp-grpo-s1
> +cluster.component_placement={actor:4,env:4,rollout:4}
> runner.logger.log_path=/workspace/data0/t072/smoke_ckpt/t072-smoke-s1/rlinf_logs
> runner.logger.experiment_name=t072-smoke-s1
< runner.resume_dir=.../t068-oft-pcp-grpo-s1/checkpoints/global_step_24
< runner.max_epochs=27
> runner.resume_dir=.../t068-oft-pcp-grpo-s1/checkpoints/global_step_27
> runner.max_epochs=28   (smoke T072_TOTAL=28; 본 run은 30)
```
- t061 s0(GPU 0)와 t068 s1/s2(GPU 2)도 placement, log_path, seed만 다르다. handover는 원래 run과 같이 `actor.model.vr_init.init_logstd=-2.5`를 붙인다. 이 값은 step-27 ckpt의 log σ로 덮이므로 원래 run과 동일하다.
- rlinf_patch.diff(0001-mlp-dagger-mse-mean)도 원래 run과 같다.

## 27 업데이트 재현 확인 (t072_summary.py, 이어 학습 전)
- place 3 seed 평균 once@27 0.721 (= 277/384; 명세의 0.722는 seed별 반올림 값 0.719/0.766/0.680의 평균), end@27 0.430, Δonce +0.096, seed별 +0.094/+0.141/+0.055. T068과 같다.
- 2단계 CI는 [+0.016, +0.174]이고 T068은 [+0.016, +0.180]이다. 같은 rng seed라도 함수 호출 순서(lineage 수와 step 수)가 달라 bootstrap 추출이 다르기 때문이며, 점추정은 같다.

## 예산
- pcp 3 × 약 0.45 GPU-h(원래 segment 3 업데이트 + eval ≈ 25분, 기동 포함), handover 약 0.9(segment ≈ 50분), smoke 약 0.4 → 약 2.6 / 상한 3.0.
- 조각마다 `used + est × (30 − ckpt)/3 + 0.1 > cap`이면 건너뛴다(SKIPPED).

## smoke 결과 (t072-smoke-s1, 2026-12-11 17:04–17:21, GPU 4)
- `T072_TOTAL=28 T072_CKPT_ROOT=/workspace/data0/t072/smoke_ckpt T072_INIT_CKPT=<t068 s1 global_step_27>`, t072_offrun.sh에서 1 업데이트와 eval 128을 돌렸다.
- rc 0, STATUS done, 0.27 GPU-h(980 s). 로그에 `Resuming training from checkpoint directory .../t068-oft-pcp-grpo-s1/.../global_step_27`가 찍혔고, checkpoint 27 → 28은 smoke_ckpt 아래에만 생겼다.
- 원래 global_step_27 폴더의 파일 7개는 mtime과 크기가 smoke 전후로 같았다(읽기만 했다).
- 피크 VRAM 21 848 MiB(OFT 기대치 약 21.5 GB, T061 smoke 21.8 GB), 시작 전 GPU 4는 1 MiB였다.
- train 64 episode(업데이트 28, once 0.594), eval 128(once 0.719, end 0.508; 1 업데이트 smoke라 본 결과 아님).
- 포트: 이 run 프로세스의 LISTEN 포트는 Ray 23000–23007, worker 23100–24498, gloo/master 24512–25603으로 모두 23000 블록 안이다. 블록 밖은 OS ephemeral(32768+) 포트와 actor의 ::1:28028 하나였다. 28028은 연결이 없는 localhost 전용 listener이고, 같은 시각 T071(GPU 2) actor에도 같은 포트가 있어 port-block 방식과는 무관하다(T068/T069 동시 실행에서도 문제가 없었다).
- t059_metrics.py는 TOTAL 27 규칙 때문에 이어 학습의 eval을 step 27로 표기한다. 그래서 run_t072.sh는 `t072_metrics.py`(TOTAL 30)를 쓴다. smoke 사본에서 T072_TOTAL=28로 확인하니 step 28로 표기됐다. smoke의 runs/metrics.json은 수정 전 것이라 27로 남아 있다.
