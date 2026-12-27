"""Train + export the 8-class Indian detector (plate, car, motorcycle, auto_rickshaw, tempo,
truck, bus, bicycle) on datasets/det8 (see build_det_dataset.py).

  stage 1: python training/train_det8.py --data datasets/veh7/veh7.yaml --export-prefix anpr_veh7 --model training/weights/yolo26n.pt --name veh7-n --epochs 15 --batch 24 --edge-size 416
  edge   : python training/train_det8.py --model training/weights/yolo26n.pt --name det8-n --epochs 20 --batch 24
  server : python training/train_det8.py --model runs/detect/det26-s3/weights/best.pt --name det8-s --epochs 15 --batch 10 --lr0 0.0005

Exports models/anpr_det8_<size>.onnx (640, NMS outside the graph like the current models)
and, with --edge-size, an extra smaller input export for Raspberry Pi class CPUs.
NOTE: Ultralytics YOLO26 weights and code are AGPL-3.0; a closed commercial deployment
needs an Ultralytics enterprise licence (or retrain an Apache-2.0 detector such as D-FINE).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--edge-size", type=int, default=None, help="also export at this input size (e.g. 416)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-only", action="store_true",
                    help="skip training: validate runs/detect/<name>/weights/best.pt and export it")
    ap.add_argument("--workers", type=int, default=6, help="data loader workers (fewer = less RAM)")
    ap.add_argument("--data", default=str(ROOT / "datasets/det8/det8.yaml"),
                    help="dataset yaml (datasets/veh7/veh7.yaml for the vehicle-first stage-1 model)")
    ap.add_argument("--export-prefix", default="anpr_det8", help="models/<prefix>_<size>.onnx")
    a = ap.parse_args()
    from ultralytics import YOLO
    data = Path(a.data)
    run_dir = ROOT / "runs/detect" / a.name
    if a.export_only:
        if not (run_dir / "weights/best.pt").exists():
            raise SystemExit(f"--export-only: {run_dir / 'weights/best.pt'} not found")
    elif a.resume and (run_dir / "weights/last.pt").exists():
        model = YOLO(str(run_dir / "weights/last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        kw = dict(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name=a.name, project=str(ROOT / "runs/detect"),
                  exist_ok=True, patience=8, cos_lr=True, close_mosaic=4, mosaic=0.5, fliplr=0.0, degrees=5.0,
                  erasing=0.4, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, scale=0.5, workers=a.workers, amp=True, seed=0,
                  plots=True, val=True)
        if a.lr0:
            kw.update(lr0=a.lr0, optimizer="AdamW", warmup_epochs=1)
        model.train(**kw)
    best = run_dir / "weights/best.pt"
    m = YOLO(str(best))
    metrics = m.val(data=str(data), imgsz=a.imgsz, batch=a.batch, split="val", plots=False, workers=a.workers)
    print("val mAP50", metrics.box.map50, "mAP50-95", metrics.box.map, flush=True)
    for i, c in enumerate(metrics.box.ap_class_index):
        print(f"  {m.names[int(c)]:14s} P {metrics.box.p[i]:.3f}  R {metrics.box.r[i]:.3f}  "
              f"mAP50 {metrics.box.ap50[i]:.3f}  mAP50-95 {metrics.box.ap[i]:.3f}", flush=True)
    size = "n" if "n" in a.name.split("-")[-1] else "s"
    for imgsz in [a.imgsz] + ([a.edge_size] if a.edge_size else []):
        out = m.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False, nms=False)
        dst = ROOT / "models" / (f"{a.export_prefix}_{size}.onnx" if imgsz == a.imgsz else f"{a.export_prefix}_{size}_{imgsz}.onnx")
        shutil.copy2(out, dst)
        print("exported", dst, flush=True)


if __name__ == "__main__":
    main()
