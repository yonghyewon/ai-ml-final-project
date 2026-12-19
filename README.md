# 3D 관절 좌표를 이용한 운동 동작 분류

영상에서 추출한 3D 관절 좌표로 스쿼트, 포워드 런지, 스탠딩 사이드 크런치를 구분한다. 한 영상에 한 가지 동작이 반복되는 경우를 대상으로 한다.

[**3D 시각화 HTML 다운로드**](https://github.com/yonghyewon/ai-ml-final-project/raw/refs/heads/main/data/output/demo.zip)　[**전체 프로젝트 다운로드**](https://github.com/yonghyewon/ai-ml-final-project/archive/refs/heads/main.zip)

**바로 실행하려면** [demo.zip](https://github.com/yonghyewon/ai-ml-final-project/raw/refs/heads/main/data/output/demo.zip)을 내려받아 압축을 푼 뒤 **demo.html**을 Chrome 또는 Edge로 연다. **영상 추가**를 누르면 내 영상도 평가할 수 있다. 파일 안에 관절 추출기와 K7 모델이 들어 있어 다운로드 후에는 Python 설치나 인터넷 연결이 필요 없다.

재학습하거나 Python으로 결과를 재현하려면 전체 프로젝트를 내려받아 압축을 푼다. 아래 경로는 `README.md`가 있는 폴더를 기준으로 한다.

| 목적 | 열 파일 | 실행 방법 |
|---|---|---|
| 새 영상 평가, 테스트 12편과 검증 6편 재생 | [data/output/demo.html](data/output/demo.html) | 압축을 푼 뒤 브라우저에서 열기. 3번 참고 |
| 전체 실험과 재학습 | [scripts/Experiments.ipynb](scripts/Experiments.ipynb) | 1번 설치 후 VS Code에서 **모두 실행** |
| 제출한 K7으로 다시 평가 | [scripts/Demo_and_Training.ipynb](scripts/Demo_and_Training.ipynb) | 1번 설치 후 첫 코드 셀 실행 |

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

학습·검증·테스트용 관절 좌표는 저장소에 포함되어 있다. p4에서 `data/output/demo.html`과 `demo.zip`을 다시 만든다. 두 파일을 모두 지우면 다시 생성할 때 브라우저용 MediaPipe 파일을 내려받으므로 인터넷 연결이 필요하다.

## 3. 데모 실행 방법

### HTML을 직접 열어 새 영상 평가하기

1. [demo.zip](https://github.com/yonghyewon/ai-ml-final-project/raw/refs/heads/main/data/output/demo.zip)을 풀고 `demo.html`을 연다. 전체 프로젝트에서는 **data → output → demo.html**에 있다. WebGL 2가 켜진 최신 데스크톱 Chrome 또는 Edge를 권장한다.
2. **영상 추가**를 눌러 한 사람의 전신이 1초 이상 보이는 MP4 또는 MOV(H.264, 512MB 이하)를 고른다. 짧게 촬영한 영상으로 먼저 확인하면 좋다.
3. **평가하기**를 누른 뒤 관절 추출이 끝나면 예측 동작과 확률이 표시된다. 실제 동작을 선택하면 정답과 예측을 비교할 수 있다. 정답 입력은 선택 사항이다. HTML에서 관절을 추출하는 도중 **뒤로가기**를 누르면 평가를 중단하고 파일 선택 결과로 돌아간다.
4. **구간별 결과 재생**으로 영상과 3D 관절을 함께 본다. **뒤로가기**는 직전 결과나 기록 목록으로 돌아간다. **영상 추가**로 다음 파일을 선택한다.

브라우저가 영상을 기기 안에서 처리한다. 새 결과는 기존 테스트 점수에 합산하지 않으며 창을 닫으면 사라진다. 영상이 열리지 않으면 H.264 MP4로 변환해 다시 선택한다.

### 저장된 오답 확인하기

- **테스트 기록 → T03 → 오답 다시 보기**를 누르면 측면 크런치를 런지로 분류한 7~8초 구간이 느리게 재생된다. T06에서는 크런치를 맞힌 장면을 볼 수 있다.
- **3D 관절** 아래에서 양 무릎 사이 거리, 팔꿈치와 무릎 사이 거리, 좌우 무릎·발목 높이 차를 선택하면 해당 관절이 강조된다. 마우스로 드래그하거나 **90° 회전**을 눌러 시점을 바꾼다.

### Python에서 같은 화면 열기

[scripts/Demo_and_Training.ipynb](scripts/Demo_and_Training.ipynb)의 첫 코드 셀을 실행하거나 프로젝트 폴더에서 다음 명령을 실행한다. 두 방법 모두 재학습 없이 [checkpoints/K7.pt](checkpoints/K7.pt)로 테스트 결과를 다시 계산한다.

```bash
python scripts/p4_predict.py --saved
```

자동으로 열리지 않으면 출력된 로컬 주소를 브라우저에서 연다. 이 주소를 사용할 때만 터미널이나 노트북 커널을 켜 둔다. 터미널에서는 `Ctrl+C`로 종료한다.

로컬 주소는 [p1_create_raw_keypoints.py](scripts/p1_create_raw_keypoints.py)와 PyTorch로 처리한다. HTML을 직접 열면 브라우저용 MediaPipe와 파일 안에 저장된 K7 가중치를 사용한다. 새 영상에서는 프레임을 읽고 좌표를 추출하는 방식에 따라 확률이 달라질 수 있다.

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
| 브라우저용 관절 추출과 K7 예측 | [utils/browser_k7.js](utils/browser_k7.js), [utils/web_model.py](utils/web_model.py) |
| MediaPipe 배포 정보 | [utils/MEDIAPIPE_NOTICE.txt](utils/MEDIAPIPE_NOTICE.txt) |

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
