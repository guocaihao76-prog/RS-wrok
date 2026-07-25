# PyTorch VDSR
Implementation of CVPR2016 Paper: "Accurate Image Super-Resolution Using 
Very Deep Convolutional Networks"(http://cv.snu.ac.kr/research/VDSR/) in PyTorch

## Usage
### Training
```
usage: main_vdsr.py [-h] [--batchSize BATCHSIZE] [--nEpochs NEPOCHS] [--lr LR]
               [--step STEP] [--cuda] [--resume RESUME]
               [--start-epoch START_EPOCH] [--clip CLIP] [--threads THREADS]
               [--momentum MOMENTUM] [--weight-decay WEIGHT_DECAY]
               [--pretrained PRETRAINED] [--gpus GPUS]
               
optional arguments:
  -h, --help            Show this help message and exit
  --batchSize           Training batch size
  --nEpochs             Number of epochs to train for
  --lr                  Learning rate. Default=0.01
  --step                Learning rate decay, Default: n=10 epochs
  --cuda                Use cuda
  --resume              Path to checkpoint
  --clip                Clipping Gradients. Default=0.4
  --threads             Number of threads for data loader to use Default=1
  --momentum            Momentum, Default: 0.9
  --weight-decay        Weight decay, Default: 1e-4
  --pretrained PRETRAINED
                        path to pretrained model (default: none)
  --gpus GPUS           gpu ids (default: 0)
```
An example of training usage is shown as follows:
```
python main_vdsr.py --cuda --gpus 0
```

### Evaluation
```
usage: eval.py [-h] [--cuda] [--model MODEL] [--dataset DATASET]
               [--scale SCALE] [--gpus GPUS]

PyTorch VDSR Eval

optional arguments:
  -h, --help         show this help message and exit
  --cuda             use cuda?
  --model MODEL      model path
  --dataset DATASET  dataset name, Default: Set5
  --gpus GPUS        gpu ids (default: 0)
```
An example of training usage is shown as follows:
```
python eval.py --cuda --dataset Set5
```

### Demo
```
usage: demo.py [-h] [--cuda] [--model MODEL] [--image IMAGE] [--scale SCALE] [--gpus GPUS]
               
optional arguments:
  -h, --help            Show this help message and exit
  --cuda                Use cuda
  --model               Model path. Default=model/model_epoch_50.pth
  --image               Image name. Default=butterfly_GT
  --scale               Scale factor, Default: 4
  --gpus GPUS           gpu ids (default: 0)
```
An example of usage is shown as follows:
```
python eval.py --model model/model_epoch_50.pth --dataset Set5 --cuda
```

### Prepare Training dataset
  - We provide a simple hdf5 format training sample in data folder with 'data' and 'label' keys, the training data is generated with Matlab Bicubic Interplotation, please refer [Code for Data Generation](https://github.com/twtygqyy/pytorch-vdsr/tree/master/data) for creating training files.

### Performance
  - We provide a pretrained VDSR model trained on [291](https://drive.google.com/open?id=1Rt3asDLuMgLuJvPA1YrhyjWhb97Ly742) images with data augmentation
  - No bias is used in this implementation, and the gradient clipping's implementation is different from paper
  - Performance in PSNR on Set5
  
| Scale        | VDSR Paper          | VDSR PyTorch|
| ------------- |:-------------:| -----:|
| 2x      | 37.53      | 37.65 |
| 3x      | 33.66      | 33.77|
| 4x      | 31.35      | 31.45 |

### Result
From left to right are ground truth, bicubic and vdsr
<p>
  <img src='Set5/butterfly_GT.bmp' height='200' width='200'/>
  <img src='result/input.bmp' height='200' width='200'/>
  <img src='result/output.bmp' height='200' width='200'/>
</p>

### Controlled AID x4 training (VDSR*)

`train_vdsr_controlled.py` keeps the original 64-channel luminance-residual
VDSR architecture, but aligns its optimization protocol with DFM-Mamba: paired
dynamic crops, 192-pixel HR patches, batch size 6, L1, Adam, and 420k updates.
The original `main_vdsr.py` workflow is unchanged.

```bash
CUDA_VISIBLE_DEVICES=0 python train_vdsr_controlled.py \
  --hr_dir /mnt/sdb/train_val_data_20250212_final/AID/train/HR \
  --lq_dir /mnt/sdb/train_val_data_20250212_final/AID/train/LR \
  --val_hr_dir /mnt/sdb/train_val_data_20250212_final/AID/val/HR \
  --val_lq_dir /mnt/sdb/train_val_data_20250212_final/AID/val/LR \
  --save_dir /mnt/sdb/train_val_data_20250212_final/guocaihao1/VDSR/experiments/vdsr_star_x4_aid_l1_adam_420k \
  --scale 4 --gt_size 192 --batch_size 6 --num_workers 4 \
  --total_iter 420000 --lr 2e-4 \
  --milestones 230000 320000 380000 400000 --gamma 0.5 \
  --val_freq 5000 --save_freq 5000 --seed 10 --cuda
```

Resume from a full training state, not from a network-only checkpoint:

```bash
python train_vdsr_controlled.py [same arguments] \
  --resume /path/to/training_states/5000.state
```

For the final comparison, test `models/net_g_best.pth` on AID, DIOR, and DOTA.
Then evaluate every method's saved RGB images with the same post-hoc metric
implementation. VDSR filenames carry the `_VDSR` suffix:

```bash
python evaluate_sr_y.py \
  --sr_dir /path/to/VDSR/SR \
  --gt_dir /mnt/sdb/train_val_data_20250212_final/AID/val/HR \
  --save_dir /path/to/common_metrics/VDSR \
  --crop_border 4 --filename_suffix _VDSR
```
