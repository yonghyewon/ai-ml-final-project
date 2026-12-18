"""영상 ID로 원본 3D 좌표와 라벨을 연결한다. 이 단계에서 테스트 파일은 읽지 않는다."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "output"
CLASSES = ["스쿼트", "포워드 런지", "스탠딩 사이드 크런치"]
CLASS_DIRS = ("0_squat", "1_forward_lunge", "2_standing_side_crunch")


def read_group(folder):
    directory = {"train": "raw_keypoints", "test": "test_keypoints"}[folder]
    source = ROOT / "data" / directory
    meta = pd.read_csv(source / "labels.csv", encoding="utf-8-sig")
    counts = {"train": 21, "val": 6} if folder == "train" else {"test": 12}
    if meta.subset.value_counts().to_dict() != counts or len(meta) != sum(counts.values()):
        raise ValueError(f"{source}의 학습·검증·테스트 분할을 확인하세요.")
    if not meta.class_id.map(dict(enumerate(CLASSES))).equals(meta.label):
        raise ValueError("클래스 번호와 동작 이름이 일치하지 않습니다.")
    names = meta.source_id.tolist()
    if folder == "train" and not meta.fps.eq(30).all():
        raise ValueError("개발 자료는 초당 30프레임을 사용합니다.")
    # CSV 순서를 유지해야 같은 시드에서 학습 배치 순서를 재현할 수 있다.
    paths = {
        row.source_id: source / CLASS_DIRS[row.class_id] / f"{row.source_id}.npy"
        for row in meta.itertuples()
    }
    if len(paths) != len(names) or set(paths.values()) != {p for p in source.glob("*/*.npy") if not p.name.startswith(".")}:
        raise ValueError(f"{directory}의 동작 폴더와 labels.csv의 영상 ID를 확인하세요.")
    raw = {k: np.load(p, allow_pickle=False).astype("float32") for k, p in paths.items()}
    for row in meta.itertuples():
        v = raw[row.source_id]
        if (
            v.ndim != 3
            or v.shape[1:] != (33, 3)
            or len(v) < 30
            or not np.isfinite(v).all()
            or len(v) != getattr(row, "frames", len(v))
        ):
            raise ValueError(f"{row.source_id} 좌표 크기 또는 값 오류")
    return meta, raw


def up(v):
    # 원자료는 MediaPipe world 좌표다. 높이는 위로 갈수록 커지게 한 번만 반전한다.
    x = v.copy()
    x[:, :, 1] *= -1
    return x


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).digest()


def load_test(dev_raw):
    meta, raw = read_group("test")
    if set(dev_raw) & set(raw) or set(map(digest, dev_raw.values())) & set(
        map(digest, raw.values())
    ):
        raise ValueError("개발 자료와 테스트에 같은 ID 또는 좌표가 있습니다.")
    return meta, {key: up(v) for key, v in raw.items()}


def main():
    meta, raw = read_group("train")
    RUN.mkdir(exist_ok=True)
    poses = {key: up(v) for key, v in raw.items()}
    np.savez_compressed(RUN / "processed.npz", **poses)
    print("p1_2 완료 · 개발 영상", len(meta), "편 · (프레임, 33, 3) → data/output/processed.npz")


if __name__ == "__main__":
    main()
