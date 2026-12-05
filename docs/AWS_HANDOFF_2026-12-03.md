# DATA302 AWS 종료 및 재개 기록

2026-12-03 기준. 기존 제출로 Overall **53.4**를 확인했다. 물체 점수 개선 실험과 새 제출 패키지는 별개다. 현재 GPU 작업은 **중단**되어 있으며, 다음 작업은 **6개 영상의 수동 포인트 입력 확정과 SAM3 포인트 추적**이다. 포인트 추적보다 뒤의 단계는 다시 진행하기로 할 때 시작한다. `result.zip`은 생성되지 않았다.

## 새 환경에서 먼저 할 일

1. GitHub `unsseo/20262R0136DATA30200`의 `main`을 clone하고 이 문서를 연다. 기존 제출본 `results.zip`, `main.zip`, `report.pdf`와 원래 모델 중간 결과는 저장소에 있다. 설치와 원본 데이터 위치는 [Linux 복원 가이드](../reproduce/README.md)를 따른다.
2. 과목에서 제공한 6개 MP4를 `data/`에 놓고, [해시·프레임 수](../reproduce/videos.json)를 확인한다. 11월 16일 `normal_02`와 `hard_02` 교환 공지를 반영해야 한다. 라이선스로 받은 `MANO_RIGHT.pkl`은 `mano_models/`에 둔다. 외부 모델 및 가중치는 복원 가이드 경로에 설치한다. 가상환경, 원본 RGB, MANO, 가중치는 GitHub 백업에 포함되지 않는다.
3. 새 서버에서 `nvidia-smi -L`과 PyTorch의 `torch.cuda.is_available()`를 확인한다. AWS 실험은 A10G 한 장에서 실행했다. 제한된 Codex 셸에서는 CUDA가 보이지 않았고, GPU 접근 허용 후 같은 서버에서 실행됐다. `nvcc`가 있는 것만으로 GPU 접근이 확인되지는 않는다.

```bash
git clone https://github.com/unsseo/20262R0136DATA30200.git
cd 20262R0136DATA30200
nvidia-smi -L
.venv-fpose/bin/python -c 'import torch; print(torch.cuda.is_available())'
```

## 수동 포인트 프롬프트 재개

두 과제 문서는 SAM3의 수동 입력으로 포인트를 명시하고, 다른 수동 개입을 금지한다. 기존 방식은 영상마다 지정한 텍스트를 SAM3에 전달했으며, 마스크를 생성하는 LLM 호출은 없었다. 텍스트 사용에 대한 조교 허용은 확인되지 않았다. 규정에 맞추려면 아래의 포인트 경로로 처음부터 재생성한다. 손은 모든 영상에서 동일한 SAM3 질의 `hand`와 물체 근접도 규칙으로 자동 선택한다.

[포인트 구현 스냅샷](../reproduce/handoff_2026-12-03/point_pipeline/)에 `track_object_best.py`, `run.py`, `config.yaml`이 있다. 기존 공통 재등록·깊이 설정을 포함한다. 스냅샷 YAML에는 파일에서 계산한 **시험용 후보 좌표**가 들어 있다. 이 값들은 사용자가 클릭한 제출용 좌표가 아니므로 교체가 필요하다. 좌표는 0번 프레임 픽셀의 `[x, y]`이고, 코드는 SAM3 API용 상대 좌표로 변환한다.

1. 아래 명령으로 6개 영상의 프레임을 모두 준비한다. 기존에 전부 추출한 영상은 건너뛴다. 0번 한 장만 있는 폴더에서 전체 실행을 시작하면 파이프라인이 프레임 추출을 건너뛸 수 있으므로 반드시 전체 수를 확인한다.
2. 로컬 프레임으로 포인트 선택 HTML을 생성한다. 브라우저에서 열어 각 영상의 **물체 내부**를 1~3곳 클릭하고 `object_points.json`을 저장한다. 원본 RGB가 포함되는 생성 HTML은 로컬 또는 허가된 과목 환경에서 사용한다.
3. 새 작업 사본에서 스냅샷 세 파일을 `main/`으로 복사한다. JSON 좌표를 `main/config.yaml`의 영상별 `object_points`에 반영한다. 공통 추적·후처리 값은 유지한다. GitHub의 기존 `main/`은 텍스트 실험도 재현할 수 있도록 별도로 보존되어 있다.
4. 처음에는 SAM3 포인트 추적만 수행한다. 새 작업 사본에 예전 `outputs/sam3_tracking`을 복원하지 않는다. 특히 `easy_01` 시험 출력이 보이는 경우 사용자 좌표로 만든 결과인지 `track_meta.json`을 확인한다. 첫 프레임 영역, 빈 마스크 수, 도중 다른 물체로 바뀌는지 확인한 뒤 다음 단계로 넘어간다.

```bash
for video in easy_01 easy_02 normal_01 normal_02 hard_01 hard_02; do
  mkdir -p "data/$video/frames"
  ffmpeg -nostdin -n -i "data/$video.mp4" -vsync 0 -start_number 0 -q:v 2     "data/$video/frames/%06d.jpg"
done
python3 reproduce/handoff_2026-12-03/build_point_picker.py
cp reproduce/handoff_2026-12-03/point_pipeline/{run.py,track_object_best.py,config.yaml} main/
# 예제 구문. 350 212 대신 본인이 지정한 easy_01 좌표를 넣는다.
.venv-sam3/bin/python main/track_object_best.py --video easy_01 --point 350 212
```

공식 SAM3 API에 `points`, `point_labels=[1, ...]`, `obj_id=1`을 주는 포인트 경로를 `easy_01`에서 실제로 시험했다. 프레임 **131/131**, 빈 마스크 **0**, 마스크 픽셀 수 범위 **1,538–1,732**였다. 시험 좌표는 `(350,212), (337,218), (362,207)`이다. 다른 5개 영상과 포인트 기반 전체 HOI 재생성은 아직 실행하지 않았다. 6개 영상의 포인트 세그멘테이션만 기준으로 약 15~20분을 예상했다.

## 포인트 승인 이후 전체 재생성

수동 포인트를 적용한 **새 작업 사본**에서 재실행한다. 입력 마스크가 바뀌면 SAM3 손 선택, MoGe의 배경 깊이 정렬, SAM 3D 메시, 스케일, HaPTIC, FoundationPose, 후처리가 영향을 받을 수 있다. 원래 GitHub 캐시는 기존 결과의 분석·복원용으로 두고, 포인트 버전에는 해당 중간 결과를 섞지 않는다. 포인트로 이미 정상 생성된 마스크만 캐시로 재사용한다. `main/run.py`는 파일 존재를 기준으로 일부 단계를 건너뛴다. 중단된 단계는 산출물이 완전한지 확인한 뒤 다시 실행한다.

```bash
.venv-sam3d/bin/python -u main/run.py --config main/config.yaml
for video in easy_01 easy_02 normal_01 normal_02 hard_01 hard_02; do
  .venv-fpose/bin/python tools/check_results.py --video "$video"
  .venv-fpose/bin/python tools/render_views.py --video_id "$video" --workers 2
done
```

`check_results.py`의 출력에서 영상마다 **17개 항목 전부**가 통과했는지 확인한다. 프로그램 종료 코드만으로는 충분하지 않다. 정면·측면 MP4 12개는 `outputs/render/`에 생기며, `ffprobe`로 각각 30fps와 원본 프레임 수를 확인한다.

## 채점 및 실험 기록

기존 리더보드 결과다. 난이도별 영상 가중치는 easy 0.10, normal 0.15, hard 0.25이며, Object·Hand·Interaction 가중치는 0.40·0.40·0.20이다. 물체와 손은 각각 영상 전체에 일정한 평행이동을 적용해 평가한다. 프레임 간 깊이 오차, 스케일 오차, 첫 프레임 대비 물체 회전 오차는 남는다.

| 영상 | Score | Object | Hand | Interaction |
|---|---:|---:|---:|---:|
| easy_01 | 84.4 | 100.0 | 77.1 | 67.9 |
| easy_02 | 52.6 | 16.9 | 83.6 | 62.3 |
| normal_01 | 43.1 | 17.4 | 60.1 | 60.4 |
| normal_02 | 47.6 | 26.6 | 48.6 | 87.6 |
| hard_01 | 61.8 | 69.7 | 44.8 | 79.9 |
| hard_02 | 42.7 | 10.2 | 64.4 | 64.0 |
| 전체 | 53.4 | 38.3 | 59.7 | 71.2 |

기존 물체 추적에서 큰 회전 점프가 FoundationPose 재등록 직후 생겼다. 문제 후보 10개는 새 연속성 조건에서 탈락했다. `main/track_pose.py`는 양방향 추적 순서에서 직전 자세를 기준으로 재등록의 회전 **60°**, 이동 **0.12m**를 제한한다. 가림 제외 실루엣 IoU를 **0.05 초과** 개선한 후보만 비교하고, 깊이·실루엣 점수에 움직임 페널티를 반영한다. 적합한 후보가 없으면 일반 추적 상태를 복원한다.

`main/optimize_hoi.py`의 `--freeze-joint-object-depth`는 물체 단독 단계의 깊이를 마지막 결합 최적화에서 유지한다. `main/run.py`는 공통 YAML의 `freeze_joint_object_depth: true`를 전달한다. `easy_02` 대체 메시의 대표 프레임은 **170 → 11**로 바꿨다. 과제는 SAM 3D 대표 프레임의 영상별 선택을 허용한다. 메시 생성, 자동 스케일, 추적, 후처리 로직과 파라미터는 공통이다.

| 실험 | 최대 회전 점프 | 물체 IoU | 손 IoU | 5mm 초과 관통 |
|---|---:|---:|---:|---:|
| hard_02 기존 | 99.5° | 0.783 | 0.731 | 0.0% |
| hard_02 연속성 | 16.8° | 0.723 | 0.721 | 0.0% |
| hard_02 연속성 및 깊이 고정 | 16.6° | 0.727 | 0.698 | 0.0% |
| easy_02 기존 | 179.0° | 0.888 | 0.841 | 80.9% |
| easy_02 연속성 | 5.3° | 0.889 | 0.841 | 82.3% |
| easy_02 연속성 및 깊이 고정 | 5.3° | 0.890 | 0.839 | 82.9% |
| easy_02 연속성 및 대체 메시 | 5.2° | 0.880 | 0.845 | 0.0% |
| easy_02 연속성·깊이 고정·대체 메시 | 5.2° | 0.877 | 0.839 | 0.0% |

물체 가시 표면의 렌더 깊이와 MoGe 깊이 차이에서 영상별 상수 오프셋을 제거한 뒤 중앙 절대 오차를 비교했다. 깊이 고정으로 `hard_02`는 **16.5 → 4.1mm**, `easy_02`는 **9.3 → 4.7mm**였다. MoGe와 SAM3 마스크를 사용한 수치는 로컬 진단이며, 정답 3D와 비교한 점수는 재채점해야 알 수 있다. `hard_02`는 회전과 깊이 진단이 개선된 대신 실루엣 IoU와 손 IoU가 내려갔다.

공통 설정을 적용한 텍스트 기반 배치는 `easy_01`, `easy_02`, `normal_01`이 검증 17/17까지 끝났고 `normal_02` 추적 중 중단했다. 해당 배치에서는 `hard_01`을 시작하지 않았으며 `hard_02`는 별도 실험이 완료됐다. 렌더링 작업도 중단했다. [중간 실험 압축](../reproduce/handoff_2026-12-03/experiment_outputs.zip)에 완료된 실험의 JSON·GLB, 체크와 추적 로그, `easy_02` 대체 메시 및 포인트 시험 마스크를 보관했다. 이 압축은 분석용이며 채점 업로드 형식이 아니다.

## 제출 직전 확인

- **Gradescope**에서는 `results.zip`을 제출한다. 채점 대상 6개 영상의 소문자 `<video_id>.json`과 `<video_id>.glb`를 압축 최상위에 정확히 12개 넣는다. 프레임 수는 131, 451, 321, 331, 601, 481 순이다. JSON의 `video_id`, `format_version`, `object.mesh`, 프레임 수와 ZIP 무결성을 확인한다.
- **LMS**에는 `main/`만 담긴 `main.zip`, 구현 설명과 어려움을 담은 **시각화 없는 최대 2쪽 PDF**, 6개 영상의 정면·측면 렌더링을 제출한다. 기존 PDF와 제출 ZIP은 이전 생성본이다. 최종 포인트 실행 결과를 확인한 뒤 새 보고서와 코드 ZIP을 맞춰 만든다.
- GLB는 단일 닫힌 삼각 메시, 좌표 단위 m, 면 10,000개 이하, 정점 30,000개 이하, 중심 좌표마다 1mm 이내이고 외부 텍스처나 버퍼가 없어야 한다. MANO는 오른손, `use_pca=False`, `flat_hand_mean=True`다. 물체 회전 6D는 행 기준이다.
- README 제출 마감은 **12월 7일 23:59**, Word에 적힌 프로젝트 시험은 **12월 8일**이다. Word 원본은 로컬의 `Final project-1 (2).docx`이며, 이 문서에는 작업 재개에 필요한 요구사항을 기록했다.

기준 문서는 [과제 README](../README.md)와 [기존 개발 기록](devlog_2026-11-26.md)이다.

[보고서 작성 참고 메모](REPORT_NOTES_2026-12-03.md)
