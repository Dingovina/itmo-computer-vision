"""ЛР3: бинарная классификация сцен «горы vs море» на ResNet18.

Задача — отличать горный пейзаж от морского (классы mountain и sea из
датасета Intel Image Classification). Подход — transfer learning: ResNet18,
предобученная на ImageNet, служит извлечением признаков; свёрточная «спина»
замораживается, обучается только новый классификатор Linear(512 -> 2) —
для двух визуально далёких классов этого достаточно.

Сплиты: seg_train (train) и seg_test (validation) из Kaggle; собственный
тест-сет (>=50 фото, каталог <класс>/<изображение>) оценивается тем же
скриптом в режиме --eval.

Запуск:
  py src/train.py --data-dir data                 # обучение (~5 мин на T4)
  py src/train.py --eval --ckpt checkpoints/best.pt --out-dir results
                                                  # метрики + confusion matrix на валидации
  py src/train.py --eval --split-dir test_images --out-dir results_test
                                                  # оценка своего тест-сета
  py src/train.py --data-dir data --limit 200 --epochs 1 --workers 0
                                                  # smoke-проверка на CPU
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: графики только в файл
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

# Классы задачи; порядок алфавитный — он же порядок индексов модели (0/1)
CLASSES = ["mountain", "sea"]

# Среднее и СКО ImageNet — нормализация под веса предобученной ResNet18
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ЛР3: mountain vs sea, файтюн головы ResNet18"
    )
    parser.add_argument("--data-dir", default="data", help="корень датасета (seg_train/, seg_test/)")
    parser.add_argument("--eval", action="store_true",
                        help="только оценка: --ckpt на seg_test (или --split-dir)")
    parser.add_argument("--split-dir", default=None,
                        help="свой тест-сет: каталог <класс>/<изображение>")
    parser.add_argument("--ckpt", default="checkpoints/best.pt", help="файл весов")
    parser.add_argument("--out-dir", default="results", help="куда писать графики и метрики")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3, help="lr для обучаемой головы")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="smoke: N изображений на сплит")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cuda|cpu (по умолчанию — авто)")
    return parser.parse_args()


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    """Train: случайный кроп и отражение (аугментации); eval: центральный кроп."""
    augment = (
        [transforms.RandomResizedCrop(img_size), transforms.RandomHorizontalFlip()]
        if train
        else [transforms.Resize(int(img_size * 256 / 224)), transforms.CenterCrop(img_size)]
    )
    return transforms.Compose(
        augment + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )


def split_dir(root: Path, name: str) -> Path:
    """Каталог сплита в корне датасета; в Kaggle-архиве он вложен (<name>/<name>/)."""
    plain = root / name
    return plain / name if (plain / name).is_dir() else plain


class TwoClassDataset(Dataset):
    """Выборка из каталога «<класс>/<изображения>» только с классами CLASSES.

    Каталоги, не входящие в CLASSES, игнорируются; индексы таргетов — 0 и 1
    в порядке CLASSES. Изображения открываются здесь же и прогоняются через
    transform.
    """

    def __init__(self, image_dir: Path, transform: transforms.Compose):
        folder = datasets.ImageFolder(str(image_dir))
        keep = {name: idx for idx, name in enumerate(CLASSES)}
        self.samples = [
            (path, keep[folder.classes[target]])
            for path, target in folder.samples
            if folder.classes[target] in keep
        ]
        if not self.samples:
            raise FileNotFoundError(f"в {image_dir} нет изображений классов {CLASSES}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), target


def build_dataset(image_dir: Path, transform, limit: int | None = None):
    """Датасет каталога; limit — случайная подвыборка (smoke-режим)."""
    dataset = TwoClassDataset(image_dir, transform)
    if limit:
        indices = random.Random(42).sample(range(len(dataset)), min(limit, len(dataset)))
        dataset = Subset(dataset, indices)
    return dataset


def build_model() -> nn.Module:
    """ResNet18 с весами ImageNet; спина заморожена, голова — новая (2 класса)."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def save_checkpoint(path: str | Path, model: nn.Module, img_size: int, val_acc: float) -> None:
    """Веса + размер входа + лучший val accuracy — всё нужное для инференса."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "img_size": img_size, "val_acc": val_acc}, path
    )


def load_checkpoint(path: str | Path, device: str) -> tuple[nn.Module, int]:
    """Модель в режиме eval + размер входа, с которым она обучалась."""
    payload = torch.load(path, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(payload["model_state"])
    return model.to(device).eval(), payload["img_size"]


def train_epoch(model: nn.Module, loader, criterion, optimizer, device: str):
    """Одна эпоха; возвращает (средний лосс, accuracy)."""
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += images.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> dict:
    """Метрики сплита: лосс, accuracy и confusion matrix (2x2)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, total = 0.0, 0, 0
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss_sum += criterion(logits, targets).item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        for true, pred in zip(targets.cpu().numpy(), preds.cpu().numpy()):
            cm[true, pred] += 1
        total += images.size(0)
    return {"loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1), "cm": cm, "n": total}


def f1_scores(cm: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """(precision, recall, F1) по каждому классу прямо из confusion matrix."""
    stats = {}
    for i, name in enumerate(CLASSES):
        precision = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0
        recall = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        stats[name] = (precision, recall, f1)
    return stats


def plot_curves(history: list[dict], path: Path) -> None:
    """Кривые train vs val (loss и accuracy) — аргумент «нет переобучения»."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "loss", "Cross-entropy"), (axes[1], "acc", "Accuracy")]:
        ax.plot(epochs, [row[f"train_{key}"] for row in history], "o-", label="train")
        ax.plot(epochs, [row[f"val_{key}"] for row in history], "s-", label="val")
        ax.set_xlabel("epoch")
        ax.set_xticks(epochs)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path, title: str) -> None:
    """Confusion matrix 2x2: строки — истинный класс, столбцы — предсказанный."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_split(result: dict, out_dir: Path, split_name: str) -> None:
    """Confusion matrix, metrics.json и текстовая сводка по сплиту."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"{split_name}\naccuracy {result['accuracy']:.3f}"
    plot_confusion_matrix(result["cm"], out_dir / "confusion_matrix.png", title)
    payload = {
        "split": split_name,
        "n": result["n"],
        "accuracy": result["accuracy"],
        "classes": CLASSES,
        "per_class": {
            name: {"precision": precision, "recall": recall, "f1": f1}
            for name, (precision, recall, f1) in f1_scores(result["cm"]).items()
        },
        "confusion_matrix": result["cm"].tolist(),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nСплит: {split_name} ({result['n']} изображений)")
    print(f"  accuracy: {result['accuracy']:.4f}")
    for name, (precision, recall, f1) in f1_scores(result["cm"]).items():
        print(f"  {name}: precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
    print(f"  confusion matrix (строки — истинный класс):\n{result['cm']}")
    print(f"  сохранено: {out_dir / 'confusion_matrix.png'}, {out_dir / 'metrics.json'}")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Режим --eval: только оценка чекпоинта на seg_test (--data-dir) или --split-dir
    if args.eval:
        if args.split_dir:
            eval_dir, label = Path(args.split_dir), f"{Path(args.split_dir).name} (собственный тест-сет)"
        else:
            eval_dir, label = split_dir(Path(args.data_dir), "seg_test"), "seg_test (валидация Kaggle)"
        model, img_size = load_checkpoint(args.ckpt, device)
        loader = DataLoader(
            build_dataset(eval_dir, build_transforms(img_size, train=False), args.limit),
            batch_size=args.batch_size,
            num_workers=args.workers,
        )
        report_split(evaluate(model, loader, device), Path(args.out_dir), label)
        return

    # Обучение
    root = Path(args.data_dir)
    train_ds = build_dataset(
        split_dir(root, "seg_train"), build_transforms(args.img_size, train=True), args.limit
    )
    val_ds = build_dataset(
        split_dir(root, "seg_test"), build_transforms(args.img_size, train=False), args.limit
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers)
    print(f"device={device}; train {len(train_ds)}, val {len(val_ds)} изображений; классы: {CLASSES}")

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
             "val_loss": val["loss"], "val_acc": val["accuracy"]}
        )
        print(
            f"эпоха {epoch}/{args.epochs}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val['loss']:.4f} acc {val['accuracy']:.4f}"
        )
        if val["accuracy"] > best_acc:
            best_acc = val["accuracy"]
            save_checkpoint(args.ckpt, model, args.img_size, best_acc)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(history, out_dir / "curves.png")
    (out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nЛучший val accuracy: {best_acc:.4f}; чекпоинт: {args.ckpt}, кривые: {out_dir / 'curves.png'}")

    # Финальная оценка лучшего чекпоинта на валидации (п.4 задания)
    model, _ = load_checkpoint(args.ckpt, device)
    report_split(evaluate(model, val_loader, device), out_dir, "seg_test (валидация Kaggle)")


if __name__ == "__main__":
    main()
