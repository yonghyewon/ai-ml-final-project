"""기본 MLP부터 K7 선택까지. 테스트 라벨과 테스트 좌표는 사용하지 않는다."""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p1_2_post_processing import CLASSES, RUN

BATCH_SIZE, EPOCHS, LR = 16, 30, 0.001
SEEDS = (42, 7, 2026)
CASES = [
    "A",
    "B",
    "C",
    "D",
    "K5",
    "D_same",
    "K1",
    "K3",
    "K7",
    "K9",
    "W16",
    "W64",
    "AVG5",
    "MED5",
    "XYZ5",
]


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class CNN(nn.Module):
    def __init__(self, channels, kernel, width=32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, width, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.Conv1d(width, width, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(width, 3),
        )

    def forward(self, x):
        # [묶음, 30프레임, 12특징] → [묶음, 12특징, 30프레임]
        return self.network(x.transpose(1, 2))


def inputs(data, name):
    if name in ("A", "B", "XYZ5"):
        return data["xyz"]
    if name == "C":
        return data["floor"]
    x = data["rel"]
    if name in ("AVG5", "MED5"):
        padded = np.pad(x, ((0, 0), (2, 2), (0, 0)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=1)
        return (np.mean if name == "AVG5" else np.median)(windows, axis=-1).astype("float32")
    return x


def fit(name, seed, train, val):
    torch.manual_seed(seed)
    x, y = torch.from_numpy(inputs(train, name)), torch.from_numpy(train["y"])
    vx, vy = torch.from_numpy(inputs(val, name)), torch.from_numpy(val["y"])
    is_mlp = name in ("A", "B", "C", "D", "D_same")
    if is_mlp:
        net = ActionMLP(input_size=x.shape[1] * x.shape[2])
    else:
        kernel = int(name[1:]) if name.startswith("K") else 5
        width = int(name[1:]) if name.startswith("W") else 32
        net = CNN(x.shape[2], kernel, width)

    # D_same은 D의 배치 순서만 CNN과 맞춘 대조 실험이다.
    rng = None if is_mlp and name != "D_same" else torch.Generator().manual_seed(seed)
    batches = DataLoader(TensorDataset(x, y), BATCH_SIZE, shuffle=True, generator=rng)
    valid = DataLoader(TensorDataset(vx, vy), BATCH_SIZE)
    weight = len(y) / (3 * torch.bincount(y).float()) if name == "B" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    best = -1
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(xb) for xb, _ in valid])
            correct = int((logits.argmax(1) == vy).sum())
            if correct > best:  # 동률이면 먼저 도달한 에포크의 가중치를 보존
                best, best_epoch = correct, epoch
                state = copy.deepcopy(net.state_dict())
                p = logits.softmax(1).numpy()

    target = val["video_y"]
    videos = np.stack([p[val["owner"] == i].mean(0) for i in range(len(target))])
    nll = -np.log(videos[np.arange(len(target)), target].clip(1e-9, 1)).mean()
    row = {
        "case": name,
        "seed": seed,
        "epoch": best_epoch,
        "windows": best,
        "videos": int((videos.argmax(1) == target).sum()),
        "nll": float(nll),
    }
    return row, state


def main(k7_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not all((RUN / f"{s}.npz").exists() for s in ("train", "val")):
        raise FileNotFoundError("먼저 python scripts/p2_create_dataset.py 를 실행하세요.")
    with np.load(RUN / "train.npz") as a, np.load(RUN / "val.npz") as b:
        train, val = dict(a), dict(b)
    rows = []
    cases = ["K7"] if k7_only else CASES
    seeds = [42] if k7_only else SEEDS
    for i, name in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {name}", flush=True)
        for seed in seeds:
            row, state = fit(name, seed, train, val)
            rows.append(row)
            if seed == 42 and name in ("A", "D", "K7"):
                ck = {"state": state, "epoch": row["epoch"], "seed": seed, "classes": CLASSES}
                if name == "K7":
                    ck.update(channels=12, kernel=7, width=32)
                    torch.save(ck, RUN / "K7.pt")
                else:
                    ck.update(input_size=30 * (99 if name == "A" else 12))
                    torch.save(ck, RUN / f"{name}.pt")
    df = pd.DataFrame(rows)
    df.to_csv(RUN / ("validation_k7.csv" if k7_only else "validation.csv"), index=False)
    ranking = df.groupby("case").agg(correct=("videos", "sum"), nll=("nll", "mean"))
    print(ranking.round(4))
    if not k7_only:
        # 보조 실험 D_same은 후보 14개에 들어가지 않는다.
        picked = ranking.drop("D_same").sort_values(["correct", "nll"], ascending=[False, True])
        print("이번 검증 결과 1위", picked.index[0], "· 보고서 비교용 모델 A, D, K7 저장")
    print("재학습한 K7 → data/output/K7.pt · 제출된 checkpoints/K7.pt는 그대로 유지")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k7-only", action="store_true", help="K7 시드 42만 재학습")
    main(parser.parse_args().k7_only)
