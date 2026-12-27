"""Fine-tune a plate model on what the server shows it (datasets/plate_crops), then export it.

  python training/train_plate_crops.py --model runs/detect/det5-bikes/weights/last.pt --name plate-crops-s
  python training/train_plate_crops.py --model runs/detect/train-5/weights/best.pt --name plate-crops-n --batch 32 --lr0 0.0008
  python training/train_plate_crops.py --resume runs/detect/plate-crops-s/weights/last.pt
  python training/train_plate_crops.py --export runs/detect/plate-crops-s/weights/best.pt --limit 0.5
  python training/train_plate_crops.py --blend old.pt new.pt --alpha 0.8 --out mixed.pt

It never writes to models/. Compare the result with `plate_crops.py score` first, then copy it.

--limit is the score from which a box of this training shall count, chosen with `plate_crops.py score
--conf` on pictures that are not in any test. The export builds it into the weights: that score becomes
the server's 0.35 ([detect] plate_conf), so no config file changes with the model. The same network as a
checkpoint is written next to it (best_server.pt), for `plate_crops.py check`.

YOLO26 checkpoints have two output heads. The server runs the dense one (its overlap filter comes
after the model), but Ultralytics by default moves the training weight to the other head: the dense
one drops from 80 % to 10 %. Here the weight stays on the dense head. best.pt is chosen by the plate
class alone, because the server ignores this model's vehicle boxes.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # inherited by the loader processes; saves several hundred MB in each

ROOT = Path(__file__).resolve().parent.parent
OTHER_HEAD = 0.25  # keeps the unused head usable (it never reaches the shared layers)
SERVER_LIMIT = 0.35  # [detect] plate_conf


def pin_server_head(trainer):
    """on_train_start: train and judge what the server uses, the dense head and the plate class."""
    from ultralytics.utils.loss import E2ELoss

    class ServerHeadLoss(E2ELoss):
        def __call__(self, preds, batch):
            preds = self.one2many.parse_output(preds)
            dense, items = self.one2many.loss(preds["one2many"], batch)
            other, _ = self.one2one.loss(preds["one2one"], batch)
            return dense + OTHER_HEAD * other, items

        def update(self):
            pass

    box = trainer.validator.metrics.box
    box.fitness = lambda: float(box.ap[list(box.ap_class_index).index(0)])  # plate mAP50-95
    if getattr(trainer.model.model[-1], "one2one_cv2", None) is None:
        return  # YOLO11: one head
    trainer.model.model[-1].end2end = False
    trainer.ema.ema.model[-1].end2end = False
    trainer.model.criterion = ServerHeadLoss(trainer.model)
    trainer.ema.ema.criterion = ServerHeadLoss(trainer.ema.ema)  # so the validation loss is about the same head
    print("training the dense head (weight 1.0, other head %.2f)" % OTHER_HEAD, flush=True)


def check_head(trainer):
    """on_fit_epoch_end: the saved model must still answer with the dense head."""
    if getattr(trainer.ema.ema.model[-1], "end2end", False):
        raise RuntimeError("the saved model switched to the other output head")


def small_memory_trainer():
    """Ultralytics starts twice as many loader processes for validation as for training (1.3 GB each)
    and keeps them alive between rounds. Validation is short, so it runs in the main process instead."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class Trainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            workers = self.args.workers
            if mode == "val":
                self.args.workers = 0
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    return Trainer


def train(a):
    from ultralytics import YOLO
    os.chdir(ROOT / "training")  # Ultralytics looks for weights/yolo26n.pt here (precision check) instead of downloading it
    model = YOLO(str(ROOT / (a.resume or a.model)))
    model.add_callback("on_train_start", pin_server_head)
    model.add_callback("on_fit_epoch_end", check_head)
    if a.resume:  # every other setting comes from the checkpoint
        model.train(trainer=small_memory_trainer(), resume=str(ROOT / a.resume), workers=a.workers)
        return
    model.train(trainer=small_memory_trainer(), data=str(ROOT / a.data), epochs=a.epochs, imgsz=640, batch=a.batch, name=a.name, project=str(ROOT / "runs/detect"), exist_ok=True,
                optimizer="AdamW", lr0=a.lr0, lrf=0.05, cos_lr=True, warmup_epochs=0.5,
                warmup_bias_lr=0.0,  # the default of 0.1 is meant for SGD and wrecks a trained model under AdamW
                patience=0, save_period=1, workers=a.workers,
                # the images already are finished model inputs: no mosaics, only slight shifts and colour changes
                mosaic=0.0, close_mosaic=0, fliplr=0.0, degrees=0.0, translate=0.05, scale=0.15, hsv_h=0.015, hsv_s=0.5, hsv_v=0.35,
                amp=True, seed=0, deterministic=False, plots=False)


def blend(a):
    """Weighted average of two checkpoints of the same network (alpha = share of the second)."""
    import torch
    old, new = (torch.load(ROOT / p, map_location="cpu", weights_only=False) for p in a.blend)
    m_old, m_new = ((c.get("ema") or c["model"]).float() for c in (old, new))
    s_old, s_new = m_old.state_dict(), m_new.state_dict()
    if s_old.keys() != s_new.keys():
        raise SystemExit("the two checkpoints are different networks")
    m_new.load_state_dict({k: (1 - a.alpha) * s_old[k] + a.alpha * v if v.is_floating_point() else v for k, v in s_new.items()})
    new.update(model=m_new.half(), ema=None, optimizer=None)
    torch.save(new, ROOT / a.out)
    print("wrote", a.out)


def move_plate_score(net, limit):
    """Shift the plate class so that a score of `limit` becomes SERVER_LIMIT. Nothing else changes: not the
    order of the boxes, not their position, not the vehicle class."""
    head = net.model[-1]
    plate = [i for i, name in net.names.items() if "plate" in name.lower()]  # the server's rule for a plate class
    if not plate:
        raise SystemExit(f"no plate class in {list(net.names.values())}")
    step = math.log(SERVER_LIMIT / (1 - SERVER_LIMIT)) - math.log(limit / (1 - limit))
    for branch in [*head.cv3, *(getattr(head, "one2one_cv3", None) or [])]:
        branch[-1].bias.data[plate] += step


def export(path, limit):
    import onnx
    import torch
    from ultralytics import YOLO
    path = ROOT / path
    if limit != SERVER_LIMIT:
        y = YOLO(str(path))
        move_plate_score(y.model, limit)
        path = path.with_name(path.stem + "_server.pt")
        torch.save({**y.ckpt, "model": y.model.half(), "ema": None, "optimizer": None}, path)
    # no `nms` argument: Ultralytics then exports the dense head, which the server expects from a plate model
    out = YOLO(str(path)).export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    m = onnx.load(out)
    for p in m.metadata_props:  # Ultralytics notes the full path of the training data: no private folder names in a file that gets shared
        p.value = p.value.replace(str(ROOT) + os.sep, "")
    onnx.save(m, out)
    print("exported", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--data", default=ROOT / "datasets/plate_crops/plate_crops.yaml")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.0004)
    ap.add_argument("--workers", type=int, default=2, help="loader processes, 1.3 GB each")
    ap.add_argument("--resume", help="last.pt of a run that was stopped")
    ap.add_argument("--export")
    ap.add_argument("--limit", type=float, default=SERVER_LIMIT, help="with --export: the score that becomes the server's 0.35")
    ap.add_argument("--blend", nargs=2)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.export:
        export(a.export, a.limit)
    elif a.blend:
        blend(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
