# Final Project - 요가 자세 분류

유튜브 요가 영상에서 MediaPipe BlazePose로 3D 관절 좌표를 뽑고, 30프레임 창을 MLP에 넣어 요가 자세 10가지를 분류했습니다. 마지막에는 제가 직접 찍은 영상으로 테스트했습니다.

클래스 10개: mountain(산), tree(나무), warrior2(전사2), triangle(삼각), child(아기), forward_fold(앉아 전굴), bridge(다리), savasana(송장), sphinx(스핑크스), catcow(고양이-소)

교수님 코드 중 `scripts/p2_create_dataset.py`와 `scripts/p3_train_mlp.py`를 수정했고, 원본은 `*_original.py`로 남겨 두었습니다. `p4_predict.py`는 입력 경로와 모델 구조(최종 모델에 맞게)만 바꿨습니다. 바꾼 곳마다 주석으로 이유를 적었습니다.

## 1. 설치

Python 3.11에서 실행했습니다. (Apple M2, CPU)

```bash
pip install -r requirements.txt
```

`environment.yml`은 교수님 템플릿에 들어 있던 파일 그대로입니다(torch가 없음). 이 프로젝트는 `requirements.txt` 기준으로 돌렸습니다.

## 2. 학습 (실행 순서)

원본 영상은 올리지 않았고 추출한 keypoint 파일(`data/raw_keypoints/<클래스>/`, 173개)만 올렸습니다. 그래서 2단계부터 실행하면 됩니다.

```bash
# 1단계 (영상이 있을 때만) data/segments.csv 의 구간마다 BlazePose keypoint 추출 → data/raw_keypoints/
python tools/extract_all.py 4

# 2단계: 데이터셋 만들기 (영상 단위로 학습/검증 분할, 학습 쪽에 좌우 반전 복사본 추가) → data/dataset_final/
python scripts/p2_create_dataset.py --group video --flip --out data/dataset_final

# 3단계: MLP 학습 (30 epoch, 2–3분) → checkpoints/best_mlp_final_wide_dropout.pth, results/final_wide_dropout/
python scripts/p3_train_mlp.py --data data/dataset_final --run final_wide_dropout --arch wide_dropout
cp checkpoints/best_mlp_final_wide_dropout.pth checkpoints/best_mlp.pth   # p4 와 데모가 쓰는 파일

# (교수님 원본 구조로 학습하려면) --arch 를 빼면 됩니다 → results/final_video_flip_ff/
python scripts/p3_train_mlp.py --data data/dataset_final --run final_video_flip_ff

# (실험용) 영상 단위 5-fold 교차검증 (몇 분) → results/cv_flip_ff/, results/cv_arch_wide_dropout/
python scripts/p3_cv.py --run cv_flip_ff --flip
python scripts/p3_cv.py --run cv_arch_wide_dropout --flip --arch wide_dropout
```

교수님 원래 설정(파일 단위 분할, 반전 없음)으로 돌리려면 옵션 없이 `python scripts/p2_create_dataset.py` → `python scripts/p3_train_mlp.py` 하면 됩니다.

제출 전에 저장소를 ZIP으로 받아 새 폴더에 풀고 위 순서대로 다시 돌려 봤습니다. 검증 0.996(14 epoch), 테스트 0.865가 그대로 나왔습니다(seed 42). 경로는 전부 저장소 기준 상대 경로입니다.

## 3. 데모 실행

제가 찍은 테스트 영상의 keypoint는 `data/test_keypoints/<클래스>/<영상>_<시작초>.npz`(23개)에 있습니다. 영상 자체는 올리지 않았습니다.

```bash
# 구간 하나를 넣어서 자세 예측 + Viser로 스켈레톤 재생 (교수님 p4)
python scripts/p4_predict.py data/test_keypoints/bridge/IMG_4938_84.npz

# 테스트 구간 23개 전부 평가 → results/test/ (혼동행렬, 구간별 정확도)
python tools/eval_test.py

# 데모 영상 만들기 (원본 영상이 있을 때만, 약 10분) → results/demo/demo.mp4
python tools/make_demo.py
```

데모 영상(`results/demo/demo.mp4`, 2분 59초)은 E-class에 올렸습니다. 영상 위에 스켈레톤, 예측 라벨, 확신도, 정답(OK/WRONG), 클래스별 확률을 같이 그렸습니다. 직접 찍은 두 회차(저와 친구가 한 회차씩)를 섞어서 열 자세가 다 나오게 했습니다. 틀리는 장면 3개(정면 아기, 발 쪽 송장, 발 넓게 벌린 산 자세)와 나무 자세에서 흔들릴 때 확신도가 떨어지는 장면도 들어 있습니다.

## 4. 결과 요약

**데이터**: 유튜브 영상 79개에서 자세를 유지하는 구간 173개(약 91분)를 골라 썼습니다. 한 영상의 구간은 학습과 검증 중 한쪽에만 들어가게 나눴습니다.

| | 영상 | 구간 | 30프레임 창 |
|---|---|---|---|
| 학습 | 67 | 135 | 7,644 (반전 포함 15,288) |
| 검증 | 19 | 38 | 2,589 |
| 테스트 (직접 촬영, 저와 친구 1회차씩) | 2 | 23 | 408 |

**정확도** (30프레임 창 기준)

| 실험 | 검증 정확도 | 비고 |
|---|---|---|
| 베이스라인 (교수님 코드 그대로, 파일 단위 분할) | 0.998 | 같은 영상의 다른 구간이 학습과 검증에 같이 들어가서 부풀려진 값 |
| 영상 단위 분할 | 0.930 (마지막 epoch 0.828) | 검증 영상이 뭐냐에 따라 크게 흔들림 |
| 영상 단위 5-fold 교차검증 | 0.923 ± 0.074 | 이후 비교 기준 |
| + 좌우 반전 증강 | **0.980 ± 0.021** | bridge↔savasana 혼동 481 → 2창 |
| + 몸 방향(yaw) 정규화 | 0.964 ± 0.026 | 정면 자세에서 회전각이 불안정해서 안 씀 |
| 모델 구조 비교: small / +Dropout / wide+Dropout / framewise | 0.975 / 0.985 / **0.989 ± 0.016** / 0.971 | Dropout 이 같은 사람을 외우는 오류(mountain→tree 73→15창)를 줄임 |
| 최종 모델 (영상 단위 분할 + 반전, wide+Dropout) | 0.996 | `checkpoints/best_mlp.pth` |
| **직접 찍은 테스트 영상** | **0.865** | 틀린 건 학습에 없는 방향·변형 (교수님 구조로는 0.855, 틀린 구간 같음) |

테스트에서 틀린 구간은 4개였고 전부 학습 데이터에 없는 경우였습니다. 머리가 카메라 쪽을 향한 아기 자세(2개), 발 쪽에서 찍은 송장, 발을 넓게 벌린 산 자세입니다. 바닥 자세는 측면 9구간이 전부 맞았습니다. 다만 2회차를 머리 반대 방향으로 찍으려던 계획이 실제로는 같은 방향으로 찍혀서, 반전 증강 효과를 테스트 영상으로 따로 확인하지는 못했습니다. 반전만 뺀 같은 모델도 테스트 0.850으로 틀린 구간이 같습니다(`results/test_noflip/`). 반전 증강의 근거는 교차검증(481 → 2창)입니다.

자세한 실험 기록과 실패 분석은 `results/EXPERIMENTS.md`, 그림은 `results/confusion_matrix.png`(검증), `results/test/confusion_matrix.png`(테스트), `results/timeline/`(테스트 영상의 시간축 예측)에 있습니다.

## 무엇을 바꿨나

- **p2_create_dataset.py**: 원래는 npz 파일 단위로 학습/검증을 나눴는데, 이 프로젝트는 npz 하나가 영상의 한 구간이라 같은 영상이 양쪽에 들어갔습니다. `--group video`로 영상 단위로 나누게 했고, `--flip`으로 학습 데이터에 좌우 반전 복사본(x 부호 반전 + 왼쪽/오른쪽 관절 번호 교환, `scripts/features.py`)을 추가했습니다. 분할 결과는 `split.csv`로 저장합니다.
- **p3_train_mlp.py**: 학습 설정(Adam 0.001, batch 16, 30 epoch)은 그대로 두고, 클래스 수를 labels.json에서 읽게 하고, 검증 혼동행렬(scikit-learn `ConfusionMatrixDisplay`, 보고서 템플릿 코드)과 클래스별 recall을 `results/<run>/`에 저장하게 했습니다. 모델 구조 비교를 위해 `--arch` 옵션과 변형 4개(`ARCHS`)를 추가했고, 최종 모델은 교수님 구조에서 은닉층을 256/128로 넓히고 Dropout 0.3을 넣은 `wide_dropout`입니다. 기본값은 여전히 원본 ActionMLP입니다.
- **p4_predict.py**: 최종 모델 구조(`wide_dropout`)로 체크포인트를 읽게 하고, 입력을 직접 찍은 테스트 구간으로 바꿨습니다. labels.json은 `data/dataset_final`에서 먼저 찾고 없으면 원래 경로(`data/dataset`)를 봅니다.
- **p3_cv.py** (추가): 영상 단위 5-fold 교차검증. 검증 영상이 바뀔 때마다 정확도가 0.83–0.99로 흔들려서, 실험 비교는 전부 이걸 기준으로 했습니다.
- **tools/**: 유튜브 검색·다운로드, 구간 추출, 구간 자동 점검, 테스트 평가, 시간축 예측, 데모 영상 스크립트입니다.

## 한계

- 학습 데이터에 없는 카메라 방향(정면 아기 자세, 발 쪽 송장)은 못 맞춥니다. MLP가 좌표를 그대로 받아서 본 적 없는 시점은 일반화가 안 됩니다. 방향 정규화를 시도했지만 정면·네발 자세에서 오히려 나빠져서 쓰지 않았습니다.
- 자세를 바꾸는 전환 구간에서는 확신도가 0.3–0.6으로 떨어집니다. 데모 영상에서 확인할 수 있습니다.
- 클래스마다 영상이 8–12개뿐이라 한 사람의 영상이 결과를 좌우합니다. 교차검증에서 같은 사람이 다른 클래스로 학습에 들어가면 그 사람을 외워서 맞히는 경우도 있었습니다(`results/cv_flip_global/`).
- 전신이 안 보이는 클로즈업, 한 화면에 여러 명, 같은 이름의 다른 변형(팔꿈치를 댄 고양이 자세)은 틀립니다.
