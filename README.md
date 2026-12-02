[![Paper](https://img.shields.io/badge/NeurIPS_2026-Paper-blue)](https://arxiv.org/abs/2611.02356)
[![Project](https://img.shields.io/badge/Project-Page-green)](https://fb-reps.github.io/TeSCo/)
[![Weights](https://img.shields.io/badge/🤗_Hugging_Face-Weights-yellow)](https://huggingface.co/bf0820/TeSCo)

# Exploiting Textual Semantics for Robust Cross-View Object Correspondence
🔮 Welcome to the official code of our work.

[**TeSCo: Exploiting Textual Semantics for Robust Cross-View Object Correspondence**](https://arxiv.org/abs/2611.02356)<br>
B. Fan, Y. Feng, Y. Huang, and H. Fan<br>
Advances in Neural Information Processing Systems (**NeurIPS**), 2026.<br>
[[project](https://fb-reps.github.io/TeSCo/)] [[arXiv](https://arxiv.org/abs/2611.02356)]

## Illustration of Idea
💡 ***Appearance changes across views, but an object's color, material and texture do not!*** <br>Can textual semantics make cross-view object correspondence more robust? Yes!

![TeSCo](assets/gen_text.png)
**Figure:** Examples of the textual descriptions TeSCo generates for query-view objects. While the visual appearance of a target may vary drastically across views and over time, its attributes, such as ***category***, ***color***, ***material*** and ***texture***, remain consistent, providing semantic cues that are complementary to visual information.

## Framework
![TeSCo](assets/framework.png)
**Figure:** Overview of TeSCo, built on SAM 2. A textual description of the target is generated from the query-view frame by a vision-language model (DAM), and its feature is used to enhance spatial view and temporal memory features through iterative textual feature refinement (***ITFR***) and text-conditioned cross-modal fusion (***TCF***). More details can be seen in the [**paper**](https://arxiv.org/abs/2611.02356).

## Implementation

### Dataset Preparation
Download [**Ego-Exo4D**](https://ego-exo4d-data.org) (a licence agreement is required) and place the correspondence data in the `data` folder with the following structure.
```
data
|_ EgoExo4D
|  |_ train
|  |  |_ [take id]
|  |  |  |_ annotation.json
|  |  |  |_ aria*                       # ego frames
|  |  |  |_ cam*                        # exo frames
|  |  |  |_ dam_frame_captions_v2       # ego-view captions (Ego->Exo)
|  |  |  |_ dam_frame_captions_v2_exo   # exo-view captions (Exo->Ego)
|  |  |_ ...
|  |_ val
|  |_ data_segswap_test                 # 291 test takes, same layout
|  |_ gt_results
|  |  |_ relations_test_from_annotationjson.json
|_ gt_results
|  |_ egoexo_test_gt.json               # Ego->Exo ground truth
|  |_ exoego_test_gt.json               # Exo->Ego ground truth
```

The object captions are generated with [DAM-3B](https://huggingface.co/nvidia/DAM-3B), once per split (shown for the test split; repeat for `train`):
```shell
# ego-view captions (used by Ego->Exo)
python tools/precompute_dam_frame_captions.py \
    --dataset_root data/EgoExo4D/data_segswap_test \
    --captions_subdir dam_frame_captions_v2 --write_every_frame

# exo-view captions (used by Exo->Ego)
python tools/precompute_dam_frame_captions.py \
    --dataset_root data/EgoExo4D/data_segswap_test \
    --exo_only --captions_subdir_exo dam_frame_captions_v2_exo --write_every_frame
```

### Model Preparation
The SAM 2.1 initialization is placed in the `checkpoint` folder and the TeSCo weights in the `checkpoints` folder.

[SAM 2.1 Hiera-B+](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt) (for training),
[roberta-base](https://huggingface.co/FacebookAI/roberta-base) (downloaded automatically),
[TeSCo weights](#pretrained-model-weights) (for evaluation)

### Requirements
The code has been tested with PyTorch 2.4/2.5 and CUDA 11.8/12.1. To install the necessary requirements, please use the commands provided below:

```shell
conda env create -f environment.yml
conda activate tesco
pip install -e .
```

### Training
Please utilize the script provided below:
```shell
python training/train.py \
    -c configs/sam2.1_training/sam2.1_hiera_b+_EgoExo_finetune.yaml \
    --use-cluster 0 --num-gpus 4
```
The config trains Exo→Ego. For Ego→Exo, set `correspondence_direction: ego_to_exo` and `caption_subdir: dam_frame_captions_v2` in
`sam2/configs/sam2.1_training/sam2.1_hiera_b+_EgoExo_finetune.yaml`, where other hyper-parameters can also be adjusted.

### Evaluation
Please utilize the script provided below:
```shell
TEST=data/EgoExo4D/data_segswap_test
REL=data/EgoExo4D/gt_results/relations_test_from_annotationjson.json

# run for Ego->Exo
python tools/correspondence_inference.py \
    --sam2_cfg sam2.1/sam2.1_hiera_b+_egoexo_text.yaml \
    --sam2_checkpoint checkpoints/tesco_ego2exo.pt \
    --base_video_dir $TEST --input_mask_dir $TEST \
    --output_mask_dir output/ego2exo --caption_subdir dam_frame_captions_v2
python evaluation/merge_pred.py --input $TEST --pred output/ego2exo --gt $REL
python evaluation/merge_results.py --input_dir data/EgoExo4D --split data_segswap_test \
    --pred_dir output/ego2exo --json_path output/ego2exo.json
python evaluation/unified_eval.py --gt data/gt_results/egoexo_test_gt.json \
    --pred output/ego2exo.json --task ego-exo --coverage both

# run for Exo->Ego
python tools/correspondence_inference.py \
    --sam2_cfg sam2.1/sam2.1_hiera_b+_egoexo_text.yaml \
    --sam2_checkpoint checkpoints/tesco_exo2ego.pt \
    --base_video_dir $TEST --input_mask_dir $TEST \
    --output_mask_dir output/exo2ego --caption_subdir dam_frame_captions_v2_exo --exo_to_ego
python evaluation/merge_pred.py --input $TEST --pred output/exo2ego --gt $REL
python evaluation/merge_results.py --input_dir data/EgoExo4D --split data_segswap_test \
    --pred_dir output/exo2ego --json_path output/exo2ego.json --swap
python evaluation/unified_eval.py --gt data/gt_results/exoego_test_gt.json \
    --pred output/exo2ego.json --task exo-ego --coverage both
```
`unified_eval.py` follows the official Ego-Exo4D protocol over all 291 test takes (a missing prediction scores 0). For multi-GPU inference, launch one process per GPU with `--gpu_id <i> --num_gpus <n>`. More details are in [`docs/SETUP.md`](docs/SETUP.md).

### Pretrained Model Weights
We provide our trained checkpoints for results reproducibility.

| Setting | resolution | url | IoU/Cont.A/Loc.E | size |
|:----:|:-----:|:-----:|:-----:|:-----:|
| Ego→Exo | 480 | [Model](https://huggingface.co/bf0820/TeSCo/resolve/main/tesco_ego2exo.pt?download=true) | 60.40/0.847/0.011 | 790 MB |
| Exo→Ego | 480 | [Model](https://huggingface.co/bf0820/TeSCo/resolve/main/tesco_exo2ego.pt?download=true) | 70.30/0.808/0.023 | 790 MB |

## Experiments
🎏 TeSCo achieves state-of-the-art performance on two challenging benchmarks, including [**Ego-Exo4D**](https://ego-exo4d-data.org) and [**HANDAL-X**](https://github.com/NVlabs/HANDAL), as shown below. Note that, the baseline is our TeSCo without textual semantics.

### Results on Ego-Exo4D
<table>
  <tr>
    <td rowspan="2" align="right"><b>Methods</b></td>
    <td colspan="3" align="center"><b>Ego→Exo</b></td>
    <td colspan="3" align="center"><b>Exo→Ego</b></td>
    <td rowspan="2" align="center"><b>mIoU</b></td>
  </tr>
  <tr>
    <td align="center"><b>IoU↑</b></td>
    <td align="center"><b>Cont.A↑</b></td>
    <td align="center"><b>Loc.E↓</b></td>
    <td align="center"><b>IoU↑</b></td>
    <td align="center"><b>Cont.A↑</b></td>
    <td align="center"><b>Loc.E↓</b></td>
  </tr>
  <tr><td align="right">XSegTx<sub>[CVPR'2024]</sub></td><td align="center">18.90</td><td align="center">0.386</td><td align="center">0.070</td><td align="center">27.10</td><td align="center">0.358</td><td align="center">0.104</td><td align="center">23.00</td></tr>
  <tr><td align="right">XMem<sub>[CVPR'2024]</sub></td><td align="center">19.30</td><td align="center">0.262</td><td align="center">0.151</td><td align="center">16.60</td><td align="center">0.240</td><td align="center">0.160</td><td align="center">17.95</td></tr>
  <tr><td align="right">XMem+XSegTx<sub>[CVPR'2024]</sub></td><td align="center">34.90</td><td align="center">0.559</td><td align="center">0.038</td><td align="center">25.00</td><td align="center">0.237</td><td align="center">0.117</td><td align="center">29.95</td></tr>
  <tr><td align="right">PCC<sub>[CVPR'2025]</sub></td><td align="center">39.01</td><td align="center">0.600</td><td align="center">0.033</td><td align="center">47.06</td><td align="center">0.590</td><td align="center">0.054</td><td align="center">43.04</td></tr>
  <tr><td align="right">ObjectRelator<sub>[ICCV'2025]</sub></td><td align="center">35.30</td><td align="center">0.540</td><td align="center">0.036</td><td align="center">40.30</td><td align="center">0.500</td><td align="center">0.068</td><td align="center">37.80</td></tr>
  <tr><td align="right">O-MaMa (k-NN)<sub>[ICCV'2025]</sub></td><td align="center">31.90</td><td align="center">0.414</td><td align="center">0.195</td><td align="center">30.90</td><td align="center">0.373</td><td align="center">0.127</td><td align="center">31.40</td></tr>
  <tr><td align="right">O-MaMa<sub>[ICCV'2025]</sub></td><td align="center">42.60</td><td align="center">0.590</td><td align="center">0.033</td><td align="center">44.10</td><td align="center">0.524</td><td align="center">0.082</td><td align="center">43.35</td></tr>
  <tr><td align="right">CCMP<sub>[CVPR'2026]</sub></td><td align="center">41.95</td><td align="center">0.669</td><td align="center">0.038</td><td align="center">47.18</td><td align="center">0.591</td><td align="center">0.081</td><td align="center">44.57</td></tr>
  <tr><td align="right">V²-SAM<sub>[CVPR'2026]</sub></td><td align="center">46.30</td><td align="center">0.616</td><td align="center">0.056</td><td align="center">49.60</td><td align="center">0.575</td><td align="center">0.078</td><td align="center">47.95</td></tr>
  <tr><td align="right">LM-EEC<sub>[NeurIPS'2025]</sub></td><td align="center">54.98</td><td align="center">0.778</td><td align="center">0.017</td><td align="center">65.77</td><td align="center">0.774</td><td align="center">0.031</td><td align="center">60.38</td></tr>
  <tr><td align="right">Baseline (ours)</td><td align="center">52.70</td><td align="center">0.719</td><td align="center">0.027</td><td align="center">58.30</td><td align="center">0.664</td><td align="center">0.043</td><td align="center">55.50</td></tr>
  <tr><td align="right">TeSCo (ours)</td><td align="center"><b>60.40</b><sub>(+7.70)</sub></td><td align="center"><b>0.847</b></td><td align="center"><b>0.011</b></td><td align="center"><b>70.30</b><sub>(+12.00)</sub></td><td align="center"><b>0.808</b></td><td align="center"><b>0.023</b></td><td align="center"><b>65.35</b><sub>(+9.85)</sub></td></tr>
</table>

### Results on HANDAL-X
|  Methods   | Training data | IoU↑ |
|  ----:  | :----:  | :----: |
| ***zero-shot*** | | |
|PSALM<sub>[ECCV'2024]</sub> | Ego-Exo4D | 39.90 |
|ObjectRelator<sub>[ICCV'2025]</sub> | Ego-Exo4D | 42.80 |
|CCMP<sub>[CVPR'2026]</sub> | Ego-Exo4D | 78.80 |
|V²-SAM<sub>[CVPR'2026]</sub> | Ego-Exo4D | 77.20 |
|Baseline (ours) | Ego-Exo4D | 75.26 |
|TeSCo (ours) | Ego-Exo4D | **85.10**<sub>(+9.84)</sub> |
| ***retraining*** | | |
|PSALM<sub>[ECCV'2024]</sub> | HANDAL-X | 83.40 |
|ObjectRelator<sub>[ICCV'2025]</sub> | HANDAL-X | 84.70 |
|CCMP<sub>[CVPR'2026]</sub> | HANDAL-X | 85.00 |
|Baseline (ours) | HANDAL-X | 83.94 |
|TeSCo (ours) | HANDAL-X | **90.00**<sub>(+6.06)</sub> |

## Acknowledgement
This repo is built on [SAM 2.1](https://github.com/facebookresearch/sam2) and the open-source release of [LM-EEC](https://github.com/juneyeeHu/LM-EEC), whose evaluation pipeline it inherits. Object captions come from [Describe Anything](https://github.com/NVlabs/describe-anything) (vendored under `third_party/`) and the text encoder is [RoBERTa](https://huggingface.co/FacebookAI/roberta-base). The task, data and official metrics are from [Ego-Exo4D](https://ego-exo4d-data.org/). We thank the authors of all of the above.

## Citation
⭐ If you find this repository useful, please consider giving it a star and citing it:
```
@inproceedings{tesco2026,
  title={Exploiting Textual Semantics for Robust Cross-View Object Correspondence},
  author={Fan, Bing and Feng, Yunhe and Huang, Yan and Fan, Heng},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License
Released under the [Apache License 2.0](LICENSE).
