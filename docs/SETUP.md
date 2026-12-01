# Setup, data and running TeSCo

The full version of the README's short instructions.

## Repository layout

```
TeSCo/
├── sam2/                     # model: SAM 2.1 + text branch (ITFR, TCF) in modeling/sam2_base.py
│   └── configs/
│       ├── sam2.1/sam2.1_hiera_b+_egoexo_text.yaml           # inference config
│       └── sam2.1_training/sam2.1_hiera_b+_EgoExo_finetune.yaml  # training config
├── training/                 # train.py, trainer, Ego-Exo4D dataset loaders, losses
├── tools/
│   ├── correspondence_inference.py      # run a checkpoint over a split
│   ├── precompute_dam_frame_captions.py # generate DAM captions
│   └── check_gt.py                      # sanity-check a ground-truth file
├── evaluation/
│   ├── merge_pred.py, merge_results.py  # per-take predictions -> one submission JSON
│   └── unified_eval.py                  # official Ego-Exo4D metrics (IoU, Cont.A, Loc.E, Exist.)
├── third_party/describe_anything/       # vendored DAM package, used only for captioning
├── checkpoints/              # put tesco_ego2exo.pt and tesco_exo2ego.pt here (not in git)
├── checkpoint/               # put sam2.1_hiera_base_plus.pt here for training (not in git)
└── data/                     # Ego-Exo4D, see below (not in git)
```

## Environment

```bash
conda env create -f environment.yml   # creates env "tesco"
conda activate tesco
pip install -e .
```

`transformers` and `nvidia/DAM-3B` are needed only to generate captions.

## Data

Ego-Exo4D is distributed under its own licence from [ego-exo4d-data.org](https://ego-exo4d-data.org).
Expected layout:

```
data/
├── EgoExo4D/
│   ├── train/<take_id>/
│   │   ├── annotation.json
│   │   ├── aria*/<frame>.jpg            # ego camera
│   │   ├── cam*/<frame>.jpg             # exo cameras
│   │   ├── dam_frame_captions_v2/       # ego-view captions (Ego->Exo)
│   │   └── dam_frame_captions_v2_exo/   # exo-view captions (Exo->Ego)
│   ├── val/...                          # same layout
│   ├── data_segswap_test/...            # same layout, 291 takes
│   └── gt_results/relations_test_from_annotationjson.json
└── gt_results/
    ├── egoexo_test_gt.json              # Ego->Exo ground truth
    └── exoego_test_gt.json              # Exo->Ego ground truth
```

The annotation and ground-truth formats are described in
[`ANNOTATION_FORMATS.md`](ANNOTATION_FORMATS.md). Check a ground-truth file before scoring:

```bash
python tools/check_gt.py data/gt_results/egoexo_test_gt.json ego-exo   # 291 takes, 132,503 scoreable rows
python tools/check_gt.py data/gt_results/exoego_test_gt.json exo-ego   # 291 takes, 132,556 scoreable rows
```

### Captions

TeSCo conditions on per-frame captions of the query-view object, generated with DAM-3B
([Describe Anything](https://github.com/NVlabs/describe-anything)). Generate them once per split:

```bash
# ego-view captions (used by Ego->Exo)
python tools/precompute_dam_frame_captions.py \
  --dataset_root data/EgoExo4D/data_segswap_test \
  --captions_subdir dam_frame_captions_v2 --write_every_frame

# exo-view captions (used by Exo->Ego)
python tools/precompute_dam_frame_captions.py \
  --dataset_root data/EgoExo4D/data_segswap_test \
  --exo_only --captions_subdir_exo dam_frame_captions_v2_exo --write_every_frame
```

Repeat for `train/` before training. Add `--shard_id <i> --num_shards <n>` to split the work across
GPUs and `--skip_existing` to resume. Every take used for inference must have its captions; check
before a long run.

## Inference

```bash
TEST=data/EgoExo4D/data_segswap_test

# Ego->Exo
python tools/correspondence_inference.py \
  --sam2_cfg sam2.1/sam2.1_hiera_b+_egoexo_text.yaml \
  --sam2_checkpoint checkpoints/tesco_ego2exo.pt \
  --base_video_dir $TEST --input_mask_dir $TEST \
  --output_mask_dir output/ego2exo --caption_subdir dam_frame_captions_v2

# Exo->Ego
python tools/correspondence_inference.py \
  --sam2_cfg sam2.1/sam2.1_hiera_b+_egoexo_text.yaml \
  --sam2_checkpoint checkpoints/tesco_exo2ego.pt \
  --base_video_dir $TEST --input_mask_dir $TEST \
  --output_mask_dir output/exo2ego --caption_subdir dam_frame_captions_v2_exo --exo_to_ego
```

- `--sam2_cfg` is relative to `sam2/configs/` (no `configs/` prefix).
- `--input_mask_dir` is required by the CLI; on Ego-Exo4D the prompt masks come from each take's
  `annotation.json`, so pointing it at the split directory is fine.
- Multi-GPU: run one process per GPU with `CUDA_VISIBLE_DEVICES=<i> ... --gpu_id <i> --num_gpus <n>`.
  `--video_list_file <txt>` restricts the run to a list of take ids.
- Takes that already have an output folder are skipped, so an interrupted run can be resumed.

## Evaluation

```bash
TEST=data/EgoExo4D/data_segswap_test
REL=data/EgoExo4D/gt_results/relations_test_from_annotationjson.json

# Ego->Exo
python evaluation/merge_pred.py --input $TEST --pred output/ego2exo --gt $REL
python evaluation/merge_results.py --input_dir data/EgoExo4D --split data_segswap_test \
  --pred_dir output/ego2exo --json_path output/ego2exo.json
python evaluation/unified_eval.py --gt data/gt_results/egoexo_test_gt.json \
  --pred output/ego2exo.json --task ego-exo --coverage both

# Exo->Ego (note --swap)
python evaluation/merge_pred.py --input $TEST --pred output/exo2ego --gt $REL
python evaluation/merge_results.py --input_dir data/EgoExo4D --split data_segswap_test \
  --pred_dir output/exo2ego --json_path output/exo2ego.json --swap
python evaluation/unified_eval.py --gt data/gt_results/exoego_test_gt.json \
  --pred output/exo2ego.json --task exo-ego --coverage both
```

`unified_eval.py` computes the Ego-Exo4D metrics — IoU, contour accuracy (Cont.A), location error
(Loc.E) and existence accuracy — at 480×480. It iterates the ground truth, so every take and frame
of the test split counts, and a missing prediction scores 0 (`--coverage gt`, the official
convention). `--coverage both` prints that number next to the prediction-only one (`--coverage
pred`); they agree when the prediction file is complete. `--out <json>` saves the summary.

## Training

```bash
python training/train.py \
  -c configs/sam2.1_training/sam2.1_hiera_b+_EgoExo_finetune.yaml \
  --use-cluster 0 --num-gpus 4
```

`sam2/configs/sam2.1_training/sam2.1_hiera_b+_EgoExo_finetune.yaml`:

| Setting | Value |
|---|---|
| Init | SAM 2.1 Hiera-B+ (`checkpoint/sam2.1_hiera_base_plus.pt`) |
| Text branch | ITFR (Eq. 6, K = 2) + TCF (Eq. 9); RoBERTa-base text encoder |
| Resolution | 480×480 |
| Batch size | 12 (3 per GPU, 4 GPUs) |
| Learning rate | 1e-5 new modules / decoder, 6e-6 image encoder; cosine to 1/10 |
| Epochs | 60 |
| Frames per clip | 8 |
| Loss weights | mask 20, dice 1, IoU 1, class 1 |
| Optimizer | AdamW, weight decay 0.1, gradient clip 0.1, bfloat16 AMP |

The config trains Exo→Ego (`correspondence_direction: exo_to_ego`,
`caption_subdir: dam_frame_captions_v2_exo`). For Ego→Exo set `ego_to_exo` and
`dam_frame_captions_v2`. `img_folder` points at `data/EgoExo4D/train`. Checkpoints go to
`training/checkpoints_EgoExo/`; `save_freq: N` keeps one every N epochs in addition to the latest
`checkpoint.pt`, and any of them can be passed to `correspondence_inference.py` directly. About
4×48 GB of GPU memory is needed at the default settings.
