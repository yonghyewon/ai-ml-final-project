"""원본별 분할을 유지하면서 MLP와 CNN의 입력을 같은 구간에서 만든다."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p1_2_post_processing import ROOT, RUN, digest

SEQ_LENGTH = 30
STRIDE = 15


def windows(x):
    if len(x) < SEQ_LENGTH:
        raise ValueError("최소 30프레임이 필요합니다.")
    return np.stack([x[i : i + SEQ_LENGTH] for i in range(0, len(x) - SEQ_LENGTH + 1, STRIDE)])


def raw_input(v):
    return windows(v.reshape(len(v), 99))


def from_floor(v):
    # 양쪽 발끝 중 낮은 점을 0으로 놓는다.
    x = v.copy()
    ground = x[:, [31, 32], 1].min(axis=1, keepdims=True)
    x[:, :, 1] = np.maximum(x[:, :, 1] - ground, 0)
    return x


def floor_input(v):
    return raw_input(from_floor(v))


def relations(v):
    """각 프레임에서 다리와 팔의 상대 위치를 12개 값으로 요약한다."""

    def distance(a, b):
        return np.linalg.norm(v[:, a] - v[:, b], axis=1)

    def height_gap(a, b):
        return np.abs(v[:, a, 1] - v[:, b, 1])

    def cosine(a, b, c):
        u, w = v[:, a] - v[:, b], v[:, c] - v[:, b]
        return (u * w).sum(1) / np.maximum(1e-6, distance(a, b) * distance(b, c))

    knee = np.stack([cosine(23, 25, 27), cosine(24, 26, 28)])
    hip = np.stack([cosine(11, 23, 25), cosine(12, 24, 26)])
    # 같은 쪽 팔꿈치와 무릎의 거리 두 개를 프레임별로 비교한다.
    elbow = np.stack([distance(13, 25), distance(14, 26)])
    return np.column_stack(
        [
            from_floor(v)[:, 23:25, 1].mean(1),
            height_gap(25, 26),
            height_gap(27, 28),
            distance(27, 28),
            distance(25, 26),
            knee.min(0),
            knee.max(0),
            hip.min(0),
            hip.max(0),
            elbow.min(0),
            elbow.max(0),
            height_gap(11, 12),
        ]
    )


def relation_input(pose):
    return windows(relations(pose))


def split_ids(meta, clips):
    if set(meta.source_id) != set(clips):
        raise ValueError("좌표와 라벨의 ID가 다릅니다. p1_2부터 다시 실행하세요.")
    train, val = [meta.loc[meta.subset == s, "source_id"].tolist() for s in ("train", "val")]
    if (len(train), len(val)) != (21, 6) or set(train) & set(val):
        raise ValueError("학습 21편과 검증 6편을 원본 단위로 나누세요.")
    if meta.groupby("credit").subset.nunique().max() > 1:
        raise ValueError("같은 출처가 학습과 검증 양쪽에 들어 있습니다.")
    if {digest(clips[k]) for k in train} & {digest(clips[k]) for k in val}:
        raise ValueError("같은 좌표가 학습과 검증 양쪽에 들어 있습니다.")
    return train, val


def build(meta, clips):
    labels = dict(zip(meta.source_id, meta.class_id))
    train, val = split_ids(meta, clips)
    for subset, ids in [("train", train), ("val", val)]:
        batches = {}
        for name, transform in [
            ("xyz", raw_input),
            ("floor", floor_input),
            ("rel", relation_input),
        ]:
            groups = [transform(clips[k]) for k in ids]
            batches[name] = np.concatenate(groups).astype("float32")
        # owner는 구간을 원본별로 묶어 영상 확률을 평균 낼 때 쓴다.
        owner = np.repeat(np.arange(len(ids)), [len(x) for x in groups])
        target = np.array([labels[k] for k in ids], dtype="int64")
        np.savez_compressed(
            RUN / f"{subset}.npz", **batches, ids=ids, owner=owner, video_y=target, y=target[owner]
        )
        print(
            subset,
            len(ids),
            "편 →",
            len(owner),
            "구간",
            "· A",
            batches["xyz"].shape,
            "· D와 K7",
            batches["rel"].shape,
        )


def main():
    src = RUN / "processed.npz"
    if not src.exists():
        raise FileNotFoundError("먼저 python scripts/p1_2_post_processing.py 를 실행하세요.")
    meta = pd.read_csv(ROOT / "data/raw_keypoints/labels.csv", encoding="utf-8-sig")
    with np.load(src, allow_pickle=False) as f:
        build(meta, dict(f))


if __name__ == "__main__":
    main()
