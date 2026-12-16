"""OverLoCK-T crack-crop classifier on both GPUs.

Same crop and split as ConvNeXt. The published ImageNet network is loaded,
then the 1000-way head is replaced with three crack types. The test split
is scored once, after the best validation checkpoint is chosen.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("JOURNAL_FRESH", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, WeightedRandomSampler

import config
from train_crop_cls import CropDataset

EPOCHS = 24
BATCH = 2
ACCUM = 2
SEED = config.SPLIT_SEED
OUT_DIR = config.MODELS_DIR / "crop_cls"
RESULT_DIR = config.RESULTS_DIR / "crop_cls"
BEST_PATH = OUT_DIR / "overlock_t_crop_best.pt"
NET_PATH = Path("/home/trhman/RoadPav/journal_fresh/third_party/overlock_net.py")


def _setup() -> tuple[int, int]:
    if "LOCAL_RANK" not in os.environ:
        return 0, 1
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    config.DEVICE = torch.device(f"cuda:{local}")
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=4))
    return local, dist.get_world_size()


def _is_main(local: int) -> bool:
    return local == 0


def _load_builder():
    spec = importlib.util.spec_from_file_location("overlock_net", NET_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.overlock_t


def _loader(samples, augment, weights, local, world):
    dataset = CropDataset(samples, augment)
    sampler = None
    if weights is not None:
        generator = torch.Generator()
        generator.manual_seed(SEED + local)
        per_rank = (len(weights) + world - 1) // world
        sampler = WeightedRandomSampler(
            weights, num_samples=per_rank, replacement=True, generator=generator
        )
    return DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=False,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )


@torch.no_grad()
def _evaluate(model, loader, device):
    from sklearn.metrics import f1_score

    model.eval()
    truth, pred, multi = [], [], []
    for images, labels, multi_label in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        pred.extend(logits.argmax(dim=1).cpu().tolist())
        truth.extend(labels.tolist())
        multi.extend(multi_label.tolist())
    f1 = f1_score(truth, pred, average="macro", zero_division=0) * 100
    per = f1_score(truth, pred, average=None, labels=[0, 1, 2], zero_division=0) * 100
    return f1, per, truth, pred, multi


def _build(local: int, world: int):
    overlock_t = _load_builder()
    if _is_main(local):
        model = overlock_t(
            pretrained=True, use_ds=False, use_gemm=False, use_checkpoint=[4, 4, 12, 2]
        )
    if world > 1:
        dist.barrier()
    if not _is_main(local):
        model = overlock_t(
            pretrained=True, use_ds=False, use_gemm=False, use_checkpoint=[4, 4, 12, 2]
        )
    last = model.head[-1]
    model.head[-1] = torch.nn.Conv2d(last.in_channels, 3, kernel_size=1)
    return model.to(config.DEVICE)


def main() -> None:
    local, world = _setup()
    random.seed(SEED + local)
    np.random.seed(SEED + local)
    torch.manual_seed(SEED + local)
    if _is_main(local):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)

    from data_loader import collect_multitask_samples, resolve_source_splits

    samples = collect_multitask_samples()
    train_s, val_s, test_s = resolve_source_splits(samples)
    if _is_main(local):
        print(f"Typed images  train {len(train_s)}  val {len(val_s)}  test {len(test_s)}")
        print(
            f"OverLoCK-T  384px  batch {BATCH} x {world} GPUs x accum {ACCUM}  "
            f"epochs {EPOCHS}  -> {BEST_PATH}"
        )

    labels = np.array([s["class_label"] for s in train_s])
    counts = np.bincount(labels, minlength=3).astype(np.float64)
    class_w = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    class_w = class_w / class_w.mean()
    sample_w = class_w[labels]
    if _is_main(local):
        print("Class weights alligator, longitudinal, transverse:", [round(float(v), 3) for v in class_w])

    train_loader = _loader(train_s, True, torch.tensor(sample_w, dtype=torch.double), local, world)
    val_loader = _loader(val_s, False, None, local, world) if _is_main(local) else None
    test_loader = _loader(test_s, False, None, local, world) if _is_main(local) else None

    model = _build(local, world)
    if world > 1:
        model = DistributedDataParallel(
            model, device_ids=[local], output_device=local, broadcast_buffers=False
        )
    raw = model.module if world > 1 else model
    head, backbone = [], []
    for name, param in raw.named_parameters():
        (head if "head" in name else backbone).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 1e-5}, {"params": head, "lr": 1e-4}],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_w = torch.tensor(class_w, dtype=torch.float32, device=config.DEVICE)

    best_f1 = -1.0
    best_epoch = -1
    for epoch in range(EPOCHS):
        raw.train()
        total = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels_b, _multi) in enumerate(train_loader):
            images = images.to(config.DEVICE, non_blocking=True)
            labels_b = labels_b.to(config.DEVICE, non_blocking=True)
            loss = F.cross_entropy(model(images), labels_b, weight=loss_w)
            (loss / ACCUM).backward()
            if (step + 1) % ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.item()) * labels_b.shape[0]
            seen += labels_b.shape[0]
        if seen and (step + 1) % ACCUM != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if _is_main(local):
            val_f1, val_per, _, _, _ = _evaluate(raw, val_loader, config.DEVICE)
            print(
                f"Epoch [{epoch + 1:02d}/{EPOCHS}]  loss={total / max(seen, 1):.4f}  "
                f"val F1={val_f1:.2f}  "
                f"alli={val_per[0]:.1f} long={val_per[1]:.1f} trans={val_per[2]:.1f}"
            )
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch + 1
                torch.save(
                    {"model": raw.state_dict(), "epoch": best_epoch, "val_f1": best_f1},
                    BEST_PATH,
                )
                print(f"  [OK] Best OverLoCK-T: {BEST_PATH}  val F1={best_f1:.2f}")
        if world > 1:
            dist.barrier()

    if _is_main(local):
        from sklearn.metrics import classification_report, confusion_matrix

        state = torch.load(BEST_PATH, map_location=config.DEVICE)
        raw.load_state_dict(state["model"])
        test_f1, test_per, truth, pred, test_multi = _evaluate(raw, test_loader, config.DEVICE)
        report = classification_report(
            truth, pred, target_names=config.CLASS_NAMES, digits=3, zero_division=0
        )
        matrix = confusion_matrix(truth, pred, labels=[0, 1, 2]).tolist()
        print("\nHeld-out test, scored once")
        print(f"Best validation epoch {best_epoch}  val F1={best_f1:.2f}")
        from presence import presence_line
        print(presence_line(test_multi, pred))
        print(f"Test macro F1={test_f1:.2f}  per class {test_per.round(2).tolist()}")
        print(report)
        print("Confusion", matrix)
        out = RESULT_DIR / "crop_cls_overlock_test.json"
        out.write_text(
            json.dumps(
                {
                    "best_epoch": best_epoch,
                    "val_macro_f1": best_f1,
                    "test_macro_f1": test_f1,
                    "test_per_class_f1": test_per.round(4).tolist(),
                    "confusion": matrix,
                    "report": report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[OK] {out}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
