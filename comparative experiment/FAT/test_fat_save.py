import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from models.FAT import FAT


class FullImageDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.HR_dir = os.path.join(root_dir, 'HR')
        self.LR_dir = os.path.join(root_dir, 'LQ')
        self.image_filenames = sorted([
            img for img in os.listdir(self.LR_dir)
            if img.endswith('.png') or img.endswith('.jpg')
        ])
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        fname = self.image_filenames[idx]
        LR_img = Image.open(os.path.join(self.LR_dir, fname)).convert('RGB')
        HR_img = Image.open(os.path.join(self.HR_dir, fname)).convert('RGB')
        LR_img = self.to_tensor(LR_img)
        HR_img = self.to_tensor(HR_img)
        return {'LR_img': LR_img, 'HR_img': HR_img, 'fname': fname}


def test_and_save(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FAT().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    torch.cuda.empty_cache()

    # FAT 使用 window_size=6（从 RuntimeError [1,21,6,21,6,128] 推断）
    # 若你后续修改了 FAT 结构导致 window_size 改变，请同步改这里
    window_size = 6

    dataset = FullImageDataset(root_dir=args.test_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    os.makedirs(args.save_dir, exist_ok=True)

    for batch in tqdm(dataloader, desc='Saving SR'):
        LR = batch['LR_img'].to(device)
        fname = batch['fname'][0]
        _, _, h, w = LR.size()

        # 把 LR pad 到 window_size 的倍数，防止 window_partition 崩溃
        pad_h = (window_size - h % window_size) % window_size
        pad_w = (window_size - w % window_size) % window_size
        if pad_h > 0 or pad_w > 0:
            LR = F.pad(LR, (0, pad_w, 0, pad_h), mode='reflect')

        with torch.no_grad():
            SR = model(LR)

        # 裁掉 padding，恢复到原始 HR 尺寸
        SR = SR[:, :, :h * args.scale, :w * args.scale]

        # 反归一化 [-1,1] -> [0,255]
        SR = ((SR * 0.5 + 0.5) * 255.0).clamp(0, 255).cpu().numpy()[0]
        SR = np.transpose(SR, (1, 2, 0)).astype(np.uint8)
        Image.fromarray(SR).save(os.path.join(args.save_dir, fname))

    print(f'Saved to: {args.save_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--test_dir', required=True)
    p.add_argument('--save_dir', required=True)
    p.add_argument('--scale', type=int, default=4)
    args = p.parse_args()
    test_and_save(args)