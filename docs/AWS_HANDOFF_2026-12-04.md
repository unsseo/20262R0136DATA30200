# DATA302 작업 기록 및 재개 명령 — 2026년 12월 4일

기준 시각은 **16:57 UTC**다. 다음 실행 후보는 **6개 영상 모두 FoundationPose 0번 프레임 등록 및 정방향 추적**이다. 수동 물체 포인트와 공통 메시 대표 프레임 선택 규칙을 사용한다. 이 후보는 별도 작업 폴더에 준비했고, 기준 시각에 GPU 재생성은 시작되지 않았다.

## 다음에 실행할 명령

A10G가 보이는 **AWS 서버 터미널**에서 실행한다. 서버의 일반 터미널에서 NVIDIA A10G를 확인했다. 제한된 Codex 셸에서는 CUDA 장치가 노출되지 않았다. 실행 스크립트가 각 단계에 필요한 프로젝트 가상환경을 직접 호출한다.

```bash
cd /home/ubuntu/DATA302_Final_Project
nvidia-smi -L
bash reproduce/run_uniform_submission.sh
```

실행 폴더는 [outputs/uniform_start0_submission/](../outputs/uniform_start0_submission/)이다. 원본 영상과 추출 RGB 프레임을 입력으로 공유하고, 새 작업 폴더에서 SAM3 물체·손 마스크, MoGe 깊이, SAM 3D 메시·스케일, HaPTIC·FoundationPose 추적, 결합 최적화, 정면·측면 렌더링을 생성한다. 첫 전체 실행은 기존 A10G 기록을 기준으로 **약 1시간 40분~2시간**을 예상한다.

- [공통 설정](../main/config.yaml)은 `object_pose_start: "0"`을 사용한다. 3개 진단 영상에서 초반 5프레임 평가가 동일한 초기 후보를 선택했으므로 이번에는 0번 한 장에서 자세를 등록한다.
- SAM 3D 대표 프레임은 6개 모두 손과 겹치지 않는 프레임 중 물체 마스크가 가장 큰 프레임을 자동 선택한다. 현재 마스크로 미리 계산한 프레임은 `easy_01=94`, `easy_02=4`, `normal_01=26`, `normal_02=303`, `hard_01=501`, `hard_02=476`이다. 새 마스크에서 실제로 선택된 번호는 실행 로그와 `track_info.json`에서 확인한다.
- 기존 결합 최적화 설정인 손 깊이 한도 ±30mm, 관통 가중치 0.012, 결합 단계의 물체 깊이 고정을 유지한다. 별도의 물체 스케일·깊이 보정 실험은 이번 후보에서 사용하지 않는다.
- 실행이 끝나면 새 작업 폴더에 `results.zip`, `main.zip`, `outputs/render/*_{front,side}.mp4`가 생성된다. `results.zip`은 영상별 17개 검사, 렌더링 프레임 수·30fps, ZIP 무결성 검사를 거친다. 기존 프로젝트 최상위의 제출 파일은 그대로 있다.

같은 A10G에서 기존 GPU 실험이 실행 중이면 종료를 확인하고 시작한다. 실행 폴더는 현재 코드와 설정의 사본을 사용하므로, 나중에 프로젝트의 `main/`을 수정하면 이미 준비한 작업 폴더와 내용이 달라질 수 있다.

## 오늘 완료한 작업

1. **수동 입력으로 전환.** [포인트 선택 HTML](../object_point_picker.html)에서 사용자가 첫 프레임의 물체 내부를 영상마다 3곳씩 골랐다. [object_points.json](../object_points.json)의 18점을 검증하고 공통 파이프라인에 반영했다. 기존 텍스트 마스크에서 자동 추출한 좌표는 초기 실험에만 사용했다.
2. **이전 데이터 분리.** 프로젝트에서 텍스트 기반 마스크·캐시·렌더링·결과 ZIP을 치웠고, 복구용으로 `/home/ubuntu/DATA302_legacy_text.CF1OYR`에 보관했다. 원본과 수동 좌표는 유지했다.
3. **수동 포인트 전체 실행.** 6개 영상에서 마스크부터 다시 생성했다. 물체 빈 마스크 0프레임, 영상별 형식 검사 17/17, 정면·측면 12개 모두 30fps 및 원본 프레임 수 일치를 확인했다.
4. **손 정렬 실험과 적용.** 결합 최적화에서 손 이동 고정, 깊이 방향 ±30mm 보정, 깊이 보정과 관통 가중치 4배를 6개 영상에서 비교했다. 마지막 방식을 반영한 결과와 코드 ZIP, 렌더링을 만들었다. 적용 직전의 수동 포인트 기본 결과는 `/home/ubuntu/DATA302_pre_penalty.y5y8kq7b`에 보관했다.
5. **Object 원인 분석과 세 영상 실험.** `easy_01`, `normal_01`, `hard_01`에 대해 0번 시작, 초반 5프레임 초기 후보 평가, 스케일·깊이 동시 보정을 비교했다. 9개 결과 모두 형식 검사 17/17을 통과했다. [세 영상 비교 JSON](../outputs/object_subset_experiments/comparison.json)

## 결과와 판단 근거

### 손 정렬 실험

| 지표 · 6개 영상 단순 평균 | 기존 자유 이동 | 손 이동 고정 | 손 깊이만 보정 | 손 깊이 보정 및 관통 가중치 4배 |
|---|---:|---:|---:|---:|
| 손 위치 오차 95백분위, px | 20.50 | 6.89 | 7.11 | 7.23 |
| 손 실루엣 IoU | 0.723 | 0.801 | 0.821 | 0.817 |
| 접촉 거리 지표, mm | 2.03 | 7.25 | 4.31 | 4.42 |
| 5mm 초과 관통 프레임 | 25.2% | 22.9% | 26.7% | 17.0% |

최종 적용 방식은 손의 화면 정렬을 대체로 지키면서 관통을 줄였다. `easy_01`의 접촉 거리 지표는 21.71mm로 남았다. 표는 로컬 진단이며 채점 점수와 직접 대응하지 않는다. [손 실험 상세 비교](../outputs/hand_depth_penalty_o2bdzcta/comparison.json)

### Gradescope에서 확인한 점수

이전 텍스트 기반 제출은 **Overall 53.4**, 현재 프로젝트 최상위의 손 깊이 보정·관통 가중치 4배 결과는 **Overall 40.6**이었다. 사용자가 확인한 최신 점수의 Object·Hand·Interaction 평균은 각각 **36.3·35.2·60.0**이었다.

| 영상 | 이전 Score | 최신 Score | 최신 Object | 최신 Hand | 최신 Interaction |
|---|---:|---:|---:|---:|---:|
| `easy_01` | 84.4 | 80.8 | 100.0 | 67.9 | 67.9 |
| `easy_02` | 52.6 | 72.2 | 80.0 | 73.4 | 54.3 |
| `normal_01` | 43.1 | 26.9 | 5.6 | 31.5 | 60.1 |
| `normal_02` | 47.6 | 68.5 | 93.7 | 36.3 | 82.8 |
| `hard_01` | 61.8 | 20.7 | 13.5 | 12.6 | 51.1 |
| `hard_02` | 42.7 | 23.2 | 0.0 | 31.0 | 54.3 |

Object는 3D 위치·회전·형상에 대한 프레임 통과율이다. 로컬 실루엣 IoU는 SAM3 마스크와 투영한 윤곽이 겹치는 정도다. grader는 영상마다 손과 물체에 각각 한 번의 상수 평행이동을 적용하고, 물체 회전을 첫 프레임 기준으로 평가한다. 따라서 시간에 따른 깊이 변화, 실제 크기, 초기 상대 회전 오차를 따로 봐야 한다. [과제 채점 기준](../README.md#64-scoring)

### Object 진단과 0번 시작의 근거

- `hard_02`의 기존 수동 포인트 결과는 476번에서 등록한 뒤 역추적했다. 역추적 중 7→6번 프레임에서 52.7°·119mm 바뀐 재등록이 채택됐고, 확대 렌더링에서도 0번부터 물체 방향이 원본과 어긋났다. 0→15번에서 물체 마스크는 97% 겹쳤고 내부 MoGe 깊이 중앙값은 약 6mm만 변했지만, FoundationPose의 회전·깊이 변화는 약 73°·105mm였다. 새 0번 시작 결과가 나오면 이 구간부터 다시 확인한다. [추적 로그](../outputs/fpose/hard_02/track_info.json)
- 3개 영상에서 **초반 5프레임 후보 평가**는 0번 한 장과 동일한 초기 후보를 골랐다. **스케일·깊이 동시 보정**은 `easy_01` IoU를 0.866 → 0.916으로 올렸지만 `normal_01`은 0.841 → 0.702, `hard_01`은 0.779 → 0.653으로 떨어졌다. 두 후자의 메시 스케일은 각각 약 11.8%, 11.7% 증가했다.
- **0번 시작**은 `hard_01`의 추적 IoU를 0.711 → 0.746, 관통률을 44.8% → 31.8%로 개선했지만, 최대 프레임 간 회전 변화는 16.4° → 22.0°로 커졌다. `normal_01`의 최종 물체 IoU는 0.841로 유지됐다. 0번 시작의 새 리더보드 점수는 아직 없다.

## 이전 실행 명령 모음

아래 명령은 모두 저장소 루트 `/home/ubuntu/DATA302_Final_Project`에서 실행한다. 최신 6개 영상 제출 후보는 위의 `run_uniform_submission.sh`다.

| 작업 | 명령 | 결과 또는 상태 |
|---|---|---|
| 포인트 선택 HTML 재생성 | `python3 reproduce/handoff_2026-12-03/build_point_picker.py` | `object_point_picker.html` |
| 수동 좌표 검증만 | `.venv-sam3/bin/python reproduce/handoff_2026-12-03/run_experiment_tracking.py --points object_points.json --validate-only` | CUDA 없이 좌표 검사 |
| 수동 포인트 SAM3 물체 추적만 | `.venv-sam3/bin/python -u reproduce/handoff_2026-12-03/run_experiment_tracking.py --points object_points.json` | `outputs/point_manual_*/` |
| 0번 시작 전체 실행 폴더 준비만 | `bash reproduce/run_uniform_submission.sh --prepare-only` | `outputs/uniform_start0_submission/` |
| 손 이동 고정 | `.venv-fpose/bin/python -u reproduce/compare_hand_translation.py` | `outputs/freeze_hand_translation_7kkq2pne/`에 완료 기록 |
| 손 깊이만 보정 | `.venv-fpose/bin/python -u reproduce/compare_hand_translation.py --depth-after outputs/freeze_hand_translation_7kkq2pne` | `outputs/hand_depth_only_5c3rb8dq/`에 완료 기록 |
| 관통 가중치 4배 | `.venv-fpose/bin/python -u reproduce/compare_hand_translation.py --penetration-after outputs/hand_depth_only_5c3rb8dq` | `outputs/hand_depth_penalty_o2bdzcta/`에 완료 기록 |
| 수동 포인트 기본 결과 검사·ZIP | `.venv-fpose/bin/python -u reproduce/run_leaderboard_ablations.py --baseline-only` | [별도 비교 ZIP](../outputs/leaderboard_ablations/01_point_free_hand/results.zip) 검증 완료 |
| 물체 깊이 고정 해제 및 이전 대표 프레임 진단 | `.venv-fpose/bin/python -u reproduce/run_leaderboard_ablations.py` | 16:57 기준 깊이 해제 3/6 최적화 결과 확인. 뒤이어 `hard_01` 596번 단독 진단을 실행하는 이전 실험이며 최신 공통 제출 후보에서는 사용하지 않는다. |
| `easy_01`, `normal_01`, `hard_01` 세 영상 Object 실험 | `.venv-fpose/bin/python -u reproduce/run_object_subset_experiments.py` | [로컬 비교](../outputs/object_subset_experiments/comparison.json) 완료 |

## 제출 전 확인

- 프로젝트 최상위 [results.zip](../results.zip), [main.zip](../main.zip), [렌더링](../outputs/render/)은 **40.6점이 확인된 설정**의 산출물이다. 새 0번 시작 후보는 별도 폴더의 ZIP과 렌더링을 사용한다.
- 새 후보의 6개 영상 Object·Hand·Interaction과 Overall을 재채점한 뒤 제출 세트를 선택한다. 특히 `hard_02` 정면 렌더의 0·7·15번에서 물체 방향과 위치를 먼저 확인한다.
- [report.pdf](../report.pdf)는 이전 버전이다. 최종으로 선택한 구현과 어려움을 시각화 없이 최대 2쪽에 반영하는 작업이 남았다. LMS에는 같은 실행의 코드 ZIP·보고서·정면/측면 12개 영상을 맞춰 제출한다.
- 이전 세션 복원 방법과 의존성은 [12월 3일 인수인계](AWS_HANDOFF_2026-12-03.md)와 [Linux 복원 가이드](../reproduce/README.md)에 있다.
