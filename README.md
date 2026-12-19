# 3D 관절 좌표를 이용한 운동 동작 분류

영상에서 추출한 3D 관절 좌표로 스쿼트, 포워드 런지, 스탠딩 사이드 크런치를 구분한다. 한 영상에 한 가지 동작이 반복되는 경우를 대상으로 한다.

[**3D 시각화 HTML 다운로드**](https://github.com/yonghyewon/ai-ml-final-project/raw/refs/heads/main/data/output/demo.zip)　[**전체 프로젝트 다운로드**](https://github.com/yonghyewon/ai-ml-final-project/archive/refs/heads/main.zip)

**저장된 결과만 볼 때**는 첫 번째 ZIP을 풀고 `demo.html`을 더블 클릭한다. Python 설치 없이 테스트 12편과 검증 6편을 재생할 수 있다. [HTML 원본 보기](data/output/demo.html)에서는 소스 코드를 확인할 수 있다.

**재학습이나 새 영상 평가**는 전체 프로젝트 ZIP을 풀고 진행한다. 아래 경로는 `README.md`가 있는 폴더를 기준으로 한다.

| 목적 | 열 파일 | 실행 방법 |
|---|---|---|
| 저장된 결과 재생 | `data/output/demo.html` | 압축을 푼 뒤 브라우저로 열기 |
| 전체 실험 및 재학습 | [scripts/Experiments.ipynb](scripts/Experiments.ipynb) | 1번 설치 후 VS Code에서 **모두 실행** |
| 제출 모델로 새 영상 평가 | [scripts/Demo_and_Training.ipynb](scripts/Demo_and_Training.ipynb) | 1번 설치 후 첫 코드 셀 실행 |

## 1. Python 버전과 설치 명령

Python 3.12 64비트를 사용했다. VS Code에서 **파일 → 폴더 열기**로 `README.md`와 [requirements.txt](requirements.txt)가 있는 폴더를 연다. **터미널 → 새 터미널**에서 다음 명령을 실행한다.

```bash
python --version
python -m pip install -r requirements.txt
```

macOS에서 Python 3.12 실행 명령이 `python3.12`이면 아래 명령에서도 `python`을 `python3.12`로 바꾼다. 노트북은 VS Code의 Python과 Jupyter 확장을 설치한 후 오른쪽 위 **커널 선택**에서 패키지를 설치한 환경을 고른다.

## 2. 학습 명령

VS Code 왼쪽 탐색기에서 `scripts` 폴더를 펼치고 [Experiments.ipynb](scripts/Experiments.ipynb)를 연 뒤 **모두 실행**을 누른다. 전처리부터 모델 비교, 추가 실험(E01, V7, E02)까지 진행한다. 마지막 셀에서 재학습한 K7의 예측 결과를 3D로 확인한다.

**터미널**로 기본 실험을 재현할 때는 프로젝트 폴더에서 **p1_2 → p2 → p3 → p4** 순서로 실행한다.

```bash
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py --trained --compare
```

| 단계 | 코드 위치 | 처리 내용 |
|---|---|---|
| p1_2 | [scripts/p1_2_post_processing.py](scripts/p1_2_post_processing.py) | 영상별 좌표와 라벨을 연결하고 위로 갈수록 값이 커지도록 y축 부호를 반전 |
| p2 | [scripts/p2_create_dataset.py](scripts/p2_create_dataset.py) | 학습 21편과 검증 6편을 각각 30프레임씩 15프레임 간격으로 분할 |
| p3 | [scripts/p3_train_mlp.py](scripts/p3_train_mlp.py) | 후보 14개와 대조군 1개를 시드 42, 7, 2026으로 학습 |
| p4 | [scripts/p4_predict.py](scripts/p4_predict.py) | 재학습한 A, D, K7을 테스트 12편에서 비교하고 3D 화면 실행 |

기존 영상의 관절 좌표는 저장되어 있다. 새 영상을 선택할 때만 [scripts/p1_create_raw_keypoints.py](scripts/p1_create_raw_keypoints.py)가 자동으로 관절 좌표를 추출한다.

## 3. 데모 실행 방법

### 저장된 결과 보기

전체 프로젝트에서는 **data → output → demo.html** 순서로 찾아 Chrome 또는 Edge로 연다. p4를 실행하면 같은 폴더에 `demo.html`과 이를 압축한 `demo.zip`이 저장된다.

- **테스트 기록 → T03 → 오답 다시 보기**를 누르면 측면 크런치를 런지로 분류한 7~8초 구간이 느리게 재생된다. T06에서는 크런치를 맞힌 장면을 볼 수 있다.
- **3D 관절** 아래에서 양 무릎 사이 거리, 팔꿈치와 무릎 사이 거리, 좌우 무릎·발목 높이 차를 선택하면 해당 관절이 강조된다. 마우스로 드래그하거나 **90° 회전**을 눌러 시점을 바꾼다.

### 새 영상 평가

VS Code에서 `scripts` 폴더의 [Demo_and_Training.ipynb](scripts/Demo_and_Training.ipynb)를 열고 첫 코드 셀을 실행한다. 터미널을 사용하는 경우 아래 명령 한 줄로 실행한다. 두 방법 모두 [checkpoints/K7.pt](checkpoints/K7.pt)를 불러오므로 재학습은 생략한다.

```bash
python scripts/p4_predict.py --saved
```

1. 브라우저가 자동으로 열리지 않으면 노트북 또는 터미널에 출력된 주소를 연다.
2. **새 영상 평가 → 영상 추가**에서 한 사람의 전신이 1초 이상 보이는 MP4 또는 MOV(H.264)를 선택하고 **평가하기**를 누른다.
3. 예측을 확인한 뒤 실제 동작을 선택하고 **구간별 결과 재생**을 누른다.

평가하는 동안 터미널이나 노트북 커널을 켜 둔다. 새 영상은 실행한 컴퓨터에서 처리하며 기존 테스트 점수에 합산하지 않는다. 터미널에서 실행한 경우 `Ctrl+C`로 종료한다.

## 4. 결과 요약

각 1초 구간의 클래스별 확률을 영상 단위로 평균해 동작을 결정했다.

| 모델 | 검증 정답 | 검증 NLL | 테스트 정답 | 정확도 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| A · 기본 MLP | 5/6 | 0.444 | 7/12 | 58.3% | 0.478 |
| D · 관절 관계 MLP | 6/6 | 0.206 | 9/12 | 75.0% | 0.709 |
| **K7 · 1D CNN** | **6/6** | **0.116** | **10/12** | **83.3%** | **0.822** |

검증 NLL은 세 시드의 평균이며 나머지는 시드 42의 결과다. 초기 후보 중 검증 6편을 모두 맞힌 모델을 비교해 평균 NLL이 가장 낮은 K7을 선택했다.

테스트에서 틀린 두 편은 모두 측면 크런치를 런지로 분류한 경우였다. 오답을 확인한 뒤 가장 확신도가 높은 구간으로 판정하는 E02를 적용하자 같은 12편을 모두 맞혔다. 구간별 오답은 126개 중 38개로 같았다. E02는 추가 실험으로 구분하고 기본 성능은 구간 평균 기준 10/12편으로 기록했다.

### 데이터와 모델 위치

| 내용 | 경로 |
|---|---|
| 학습 21편·검증 6편의 관절 좌표 | [data/raw_keypoints/](data/raw_keypoints/) 아래 동작별 폴더의 `.npy` 파일 |
| 학습·검증 구분, 동작 라벨, 출처 | [data/raw_keypoints/labels.csv](data/raw_keypoints/labels.csv) |
| 테스트 12편의 관절 좌표 | [data/test_keypoints/](data/test_keypoints/) 아래 동작별 폴더의 `.npy` 파일 |
| 테스트 동작 라벨 | [data/test_keypoints/labels.csv](data/test_keypoints/labels.csv) |
| 전처리한 관절 좌표 | [data/output/processed.npz](data/output/processed.npz) |
| 학습 80구간과 검증 20구간 | [data/output/train.npz](data/output/train.npz), [data/output/val.npz](data/output/val.npz) |
| 제출한 최종 모델 | [checkpoints/K7.pt](checkpoints/K7.pt) |
| 다시 학습한 모델 | [data/output/A.pt](data/output/A.pt), [data/output/D.pt](data/output/D.pt), [data/output/K7.pt](data/output/K7.pt) |
| 3D 화면 생성과 재생 | [utils/visualize.py](utils/visualize.py), [utils/viewer.html.in](utils/viewer.html.in) |

원본 영상과 제출용 데모 영상은 저장소에 포함하지 않았다.

### 결과 파일 위치

결과는 [data/output/](data/output/) 폴더에 저장된다.

| 확인할 내용 | 파일 |
|---|---|
| 모델별 검증·테스트 결과 | [summary.csv](data/output/summary.csv) |
| 기본 실험과 추가 실험의 검증 결과 | [validation.csv](data/output/validation.csv), [all_experiments.csv](data/output/all_experiments.csv) |
| A, D, K7의 테스트 성능과 혼동 행렬 | [experiments_scores.csv](data/output/experiments_scores.csv), [experiments_confusion.csv](data/output/experiments_confusion.csv) |
| K7 단독 평가 결과 | [k7_scores.csv](data/output/k7_scores.csv), [k7_confusion.csv](data/output/k7_confusion.csv) |
| 학습 곡선, 필터 크기 비교, 혼동 행렬 | [k7_learning.png](data/output/k7_learning.png), [kernels.png](data/output/kernels.png), [confusion.png](data/output/confusion.png) |
| 필터 크기 비교와 혼동 행렬의 벡터 이미지 | [kernels.svg](data/output/kernels.svg), [confusion.svg](data/output/confusion.svg) |
| SC07 특징별 분석과 정지 구간 실험 | [sc07_probe.csv](data/output/sc07_probe.csv), [waiting.csv](data/output/waiting.csv) |
| 3D 재생 화면과 T03 오답 예시 | [demo.html](data/output/demo.html), [demo.zip](https://github.com/yonghyewon/ai-ml-final-project/raw/refs/heads/main/data/output/demo.zip), [demo.png](data/output/demo.png) |

![K7이 측면 크런치를 런지로 분류한 T03 구간](data/output/demo.png)
