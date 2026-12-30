# Licence list

State of 2026-12-30, version 1.1.0. "Stated by the owner" means: told to us by the owner of the project, the page of the
source was not checked. This list is not legal advice.

## Models in the server version

| File | What | Architecture and start weights | Licence |
|---|---|---|---|
| `plate_dfine_s.onnx` | finds plates | D-FINE-S, trained here from its COCO weights | code and weights Apache-2.0 |
| `vehicle_dfine_s.onnx` | finds vehicles, 8 types | D-FINE-S, trained here from its COCO weights | code and weights Apache-2.0 |
| `person_dfine_s.onnx` | recognises people | D-FINE-S, COCO weights unchanged | code and weights Apache-2.0 |
| `vehicle_color.onnx` | vehicle colour | own small network, trained here from zero; the labels were made with SigLIP 2 | ours; SigLIP 2 is Apache-2.0 |
| `plate_verifier.onnx` | plate or not | own small network, trained here | ours (see "Still open") |
| `plate_ocr_lite.onnx` | reads the plate | own small network, trained here; the texts were read by an AI (Claude) | ours |

D-FINE: https://github.com/Peterande/D-FINE (commit c09540b), weights of its release `dfinev1.0`, only those trained on COCO.
The Apache-2.0 text must be delivered with the models: `models/LICENSE-APACHE-2.0.txt`.

## Raspberry Pi version

| File | What | Architecture and start weights | Licence |
|---|---|---|---|
| `plate_dfine_n.onnx` | finds plates | D-FINE-N, trained here from its COCO weights | code and weights Apache-2.0 |
| `vehicle_dfine_n_416.onnx` | finds vehicles, 8 types | D-FINE-N, trained here from its COCO weights | code and weights Apache-2.0 |

The other models are the ones of the server version. The Ultralytics models (AGPL-3.0) were replaced on 2026-12-30 and are
no longer part of the product.

## Photo sets

| Set | Photos | Source | Licence | Commercial use |
|---|---|---|---|---|
| UVH-26 (`datasets/uvh26`) | road cameras, Bengaluru | Indian Institute of Science, https://huggingface.co/datasets/iisc-aim/UVH-26 | CC BY 4.0 | yes, with attribution |
| NPDS, Indian Number Plate Dataset (`V_P_I_...` in `datasets/typed`), 17,529 | Indian vehicles, many from gate cameras | V. Talaviya and others, Kadi Sarva Vishwavidyalaya, Mendeley Data, https://doi.org/10.17632/sxrnr7hwtk.1. Confirmed by file names | CC BY 4.0 (read on the page, 2026-12-28) | yes, with attribution; changes: new labels, new splits |
| Vehicle Registration Plates (`krm_...` in `datasets/typed`), 6,943 | cars and motorcycles | Augmented Startups on Roboflow, through https://huggingface.co/datasets/keremberke/license-plate-object-detection | CC BY 4.0 (read on the page, 2026-12-28) | yes, with attribution; changes: new labels, new splits |
| Rest of `datasets/typed`, 4,543: `d3_` and `ggl_` (1,072), `olx_` and `vid_` (1,247), `images__...` (1,224), `train001...` (1,000) | web, phone and video pictures | no page with a clear licence found; the owner states Kaggle, MIT | **not cleared** | **not confirmed** |
| Poribohon-BD (`datasets/extra/poribohon`), next version | Bangladeshi vehicles: tractors, carts, rickshaws, streets | Tabassum, Ullah, Al-nur, Shatabda, Mendeley Data, https://doi.org/10.17632/pwyyg8zmk5.2 | CC BY 4.0 (read from the page's data, 2026-12-29). Some photos carry stock-photo watermarks, so parts come from the web | yes, with attribution; see the note on web photos below |
| Augmented Bangladesh Traffic Dataset (`datasets/extra/abtd`), next version, unaugmented pictures only | streets at night, in fog and rain | Mondal, Halder, Rahman, Mendeley Data, https://doi.org/10.17632/2f9jp8bj45.4 | CC BY 4.0 (read from the page's data, 2026-12-29) | yes, with attribution |
| Excavators (`datasets/extra/excavators`), next version | excavators, loaders, dump trucks | Roboflow 100, https://huggingface.co/datasets/LibreYOLO/excavators-czvg9 | CC BY 4.0 (read on the page, 2026-12-29) | yes, with attribution |
| JCB sample (`datasets/extra/jcb`), 201, next version | JCB machines in India | DataCluster Labs, https://www.kaggle.com/datasets/dataclusterlabs/jcb-image-dataset | Kaggle licence field: CC0. The text of the page offers a paid licence for the larger set | by the licence field yes |
| Open Images V7, 1,742 (`datasets/extra/negatives`), next version | people, animals, toys, no vehicles | https://storage.googleapis.com/openimages/web/index.html | boxes CC BY 4.0, photos listed as CC BY 2.0 | yes, with attribution |
| Own camera pictures (`evidence/live`, `data/evidence`) | field cameras | cameras of the project | own | agreement with the camera operators needed |
| COCO 2017 (only inside the start weights) | | https://cocodataset.org | annotations CC BY 4.0; photos under the terms of Flickr | through the published weights |

### Kaggle pages checked on 2026-12-28

| Kaggle page | Licence shown there | Used here |
|---|---|---|
| `sunrajbishnolia/license-plate-detection` | "Other (specified in description)"; the description names no licence. The `data.yaml` inside the download names the original: Roboflow `synergy-kh2hc/inference-license-plates-jjirq` version 2, **CC BY 4.0** | Partly the same photos: 195 of the first 344 different file names also occur in `datasets/typed` (`d3_...`, `ggl_...`). The full set is added for the next training by decision of the owner, 2026-12-28 |
| `dataclusterlabs/indian-vehicle-dataset` | "Data files (c) Original Authors"; the page offers a paid licence for commercial use. **Not MIT** | Not in the models of 1.1.0. Added for the next training by decision of the owner, 2026-12-28 |

So the `d3_` and `ggl_` photos are not MIT; those also found in the Roboflow set are published there as CC BY 4.0.

CC BY 4.0 covers what the publishers could license. NPDS, Poribohon-BD and the Roboflow sets may contain web photos of other people.

## Software

- ONNX Runtime: MIT. The Rust libraries used can all be used under permissive licences
  (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0, CDLA-Permissive-2.0; read from `cargo metadata` on 2026-12-28).
  Added 2026-12-29: `jpeg-encoder`, "(MIT OR Apache-2.0) AND IJG"; the IJG licence asks for this line in the documentation:
  this software is based in part on the work of the Independent JPEG Group.
- ffmpeg is a separate program (LGPL or GPL, depending on the build). It is started, not linked.
- NVIDIA version: NVIDIA's CUDA libraries are proprietary; their EULA has rules for passing them on inside an image.

## Still open

- Some training scripts still use Ultralytics to make labels: `build_det_dataset.py`, `build_typed_dataset.py`,
  `train_plate_verifier.py` (masking), `plate_crops.py`, and the old trainers `train_det8.py`, `train_plate_crops.py`,
  `export_models.py`, `eval_detector.py`. The three D-FINE models were trained without Ultralytics code. `plate_verifier.onnx` contains no
  Ultralytics weights, but an Ultralytics model chose which parts of its training pictures were masked. Part of the labels
  in `datasets/typed`, `det8` and `veh7` was first made by Ultralytics models.
- The history of this Git repository still contains the old AGPL-3.0 models.
