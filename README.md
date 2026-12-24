# Frequency-Decomposed Style Hallucination for Domain-Generalized Semantic Segmentation - FreSH

## Setup

```
conda create -n fresh python=3.10 -y
conda activate fresh
pip install -r requirements.txt
```

## Data

| Dataset | Download page | What to download | Put it in |
|---|---|---|---|
| GTA5 | https://download.visinf.tu-darmstadt.de/data/from_games/ | `01_images.zip` ... `10_images.zip`, `01_labels.zip` ... `10_labels.zip` | `data/gta5/images`, `data/gta5/labels` |
| SYNTHIA | https://synthia-dataset.net/downloads/ | SYNTHIA-RAND-CITYSCAPES | `data/synthia/RGB`, `data/synthia/GT/LABELS` |
| Cityscapes | https://www.cityscapes-dataset.com/downloads/ | `leftImg8bit_trainvaltest.zip`, `gtFine_trainvaltest.zip` | `data/cityscapes/leftImg8bit`, `data/cityscapes/gtFine` |
| BDD100K | http://bdd-data.berkeley.edu/ | the 10K images and the semantic segmentation labels | `data/bdd100k/images/10k`, `data/bdd100k/labels/sem_seg` |
| Mapillary Vistas | https://www.mapillary.com/dataset/vistas | Vistas v1.2 | `data/mapillary/config.json`, `data/mapillary/validation` |
| WildDash 2 | https://wilddash.cc/ | the public frames (`wd_public_02.zip`) | `data/wilddash2/images`, `data/wilddash2/labels` |

Convert the labels to Cityscapes train IDs:

```
python tools/convert_datasets/gta5.py data/gta5 --nproc 8
python tools/convert_datasets/synthia.py data/synthia --nproc 8
python tools/convert_datasets/cityscapes.py data/cityscapes
python tools/convert_datasets/bdd100k.py data/bdd100k
python tools/convert_datasets/mapillary.py data/mapillary
python tools/convert_datasets/wilddash2.py data/wilddash2
```

Expected tree:

```
data/
  gta5/        images/*.png  labels/*_labelTrainIds.png
               sample_class_stats.json  sample_class_stats_dict.json  samples_with_class.json
  synthia/     RGB/*.png  GT/LABELS/*_labelTrainIds.png
               sample_class_stats.json  sample_class_stats_dict.json  samples_with_class.json
  cityscapes/  leftImg8bit/val/<city>/*_leftImg8bit.png  gtFine/val/<city>/*_gtFine_labelTrainIds.png
  bdd100k/     images/10k/val/*.jpg  labels/sem_seg/masks/val/*.png
  mapillary/   validation/images/*.jpg  validation/labels/*_labelTrainIds.png
               half/val_img/*.jpg  half/val_label/*.png
  wilddash2/   images/*.jpg  labels/*_labelTrainIds.png
```

## Pretrained weights

Download the files into `pretrained/` (`mkdir -p pretrained`), then convert them:

| Backbone | File | Put it in |
|---|---|---|
| MiT-B5 | https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b5.pth | `pretrained/mit_b5.pth` |
| ResNet-101 | https://download.pytorch.org/models/resnet101-5d3b4d8f.pth | `pretrained/resnet101-5d3b4d8f.pth` |
| DINOv2-L | https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth | `pretrained/dinov2_vitl14_pretrain.pth` |

```
MMSEG_DIR=$(python -c "import mmseg, os; print(os.path.dirname(mmseg.__file__))")
python "$MMSEG_DIR/.mim/tools/model_converters/mit2mmseg.py" pretrained/mit_b5.pth pretrained/mit_b5_mmseg.pth
python tools/convert_weights/dinov2.py pretrained/dinov2_vitl14_pretrain.pth pretrained/dinov2_converted.pth
python tools/convert_weights/dinov2_sora.py pretrained/dinov2_vitl14_pretrain.pth pretrained/dinov2_sora_converted.pth
```

## Train

```
python tools/train.py configs/fresh_mitb5_gta5.py
python tools/train.py configs/fresh_mitb5_synthia.py
python tools/train.py configs/fresh_dinov2l_rein_gta5.py
python tools/train.py configs/fresh_dinov2l_lora_gta5.py
python tools/train.py configs/fresh_dinov2l_soma_gta5.py
torchrun --nproc_per_node=2 tools/train.py configs/fresh_resnet101_gta5.py --launcher pytorch
torchrun --nproc_per_node=2 tools/train.py configs/fresh_resnet101_synthia.py --launcher pytorch
```

## Checkpoint selection

Run after training is complete:

```
python tools/select_checkpoint.py configs/fresh_mitb5_gta5.py work_dirs/fresh_mitb5_gta5
```

## Checkpoint evaluation

Download into `checkpoint/`: [mitb5_seed1_wdpick.pth](https://drive.google.com/file/d/1T5n42TGrV2DfVS65sRdkjCPF3j6LvUbJ/view?usp=sharing), [mitb5_seed2_wdpick.pth](https://drive.google.com/file/d/1l7jM_H3Occ2G1PEugZUnAVmRqsmJlau4/view?usp=sharing), [mitb5_seed3_wdpick.pth](https://drive.google.com/file/d/1nUt__FFDMQB_G9cFbw72JZra-9ZdFBDA/view?usp=sharing)

```
python tools/test.py configs/fresh_mitb5_gta5.py checkpoint/mitb5_seed2_wdpick.pth --dataset cityscapes/bdd100k/mapillary
```

## Acknowledgement

We thank the authors of [MMSegmentation](https://github.com/open-mmlab/mmsegmentation),
[RobustNet](https://github.com/shachoi/RobustNet), [DAFormer](https://github.com/lhoyer/DAFormer),
[Rein](https://github.com/w1oves/Rein) and [SoMA](https://github.com/ysj9909/SoMA) for releasing their code.

## Citation

```
@article{fresh,
  title   = {TBA},
  author  = {TBA},
  journal = {TBA},
  year    = {TBA}
}
```
