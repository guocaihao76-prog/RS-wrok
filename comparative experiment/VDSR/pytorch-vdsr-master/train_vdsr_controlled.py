from __future__ import print_function

import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from paired_vdsr_dataset import PairedVDSRDataset
from test_vdsr_remote import bgr2y, calculate_psnr, calculate_ssim, list_pairs
from vdsr import Net


class IterationMultiStepScheduler(object):
    """Version-stable multistep schedule applied before each iteration."""

    def __init__(self, optimizer, milestones, gamma=0.5):
        self.optimizer = optimizer
        self.milestones = sorted(int(value) for value in milestones)
        self.gamma = float(gamma)
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_iteration = 0

    def step(self, iteration):
        self.last_iteration = int(iteration)
        decay_count = sum(self.last_iteration >= value
                          for value in self.milestones)
        factor = self.gamma ** decay_count
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * factor

    def state_dict(self):
        return {
            "milestones": self.milestones,
            "gamma": self.gamma,
            "base_lrs": self.base_lrs,
            "last_iteration": self.last_iteration,
        }

    def load_state_dict(self, state):
        self.milestones = list(state["milestones"])
        self.gamma = float(state["gamma"])
        self.base_lrs = list(state["base_lrs"])
        self.last_iteration = int(state["last_iteration"])
        self.step(self.last_iteration)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train VDSR* with the unified DFM-Mamba protocol")
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--lq_dir", required=True)
    parser.add_argument("--val_hr_dir", required=True)
    parser.add_argument("--val_lq_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--gt_size", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--total_iter", type=int, default=420000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--milestones", nargs="+", type=int,
                        default=[230000, 320000, 380000, 400000])
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--val_freq", type=int, default=5000)
    parser.add_argument("--save_freq", type=int, default=5000)
    parser.add_argument("--print_freq", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--expected_train_pairs", type=int, default=3000)
    parser.add_argument("--expected_val_pairs", type=int, default=900)
    parser.add_argument("--resume", default="")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpus", default="0")
    return parser.parse_args()


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng_state(cuda):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if cuda:
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state, cuda):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if cuda and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def append_csv(path, header, row):
    exists = os.path.isfile(path)
    with open(path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(header)
        writer.writerow(row)


def load_checkpoint(path):
    kwargs = {"map_location": lambda storage, loc: storage}
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        # PyTorch 1.1 does not provide the weights_only argument.
        return torch.load(path, **kwargs)


def validate(model, pairs, scale, device):
    model.eval()
    psnrs, ssims = [], []
    with torch.no_grad():
        for stem, lq_path, hr_path in pairs:
            lq = cv2.imread(lq_path, cv2.IMREAD_COLOR)
            hr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
            if lq is None or hr is None:
                raise RuntimeError("Failed to read validation pair {}".format(stem))
            h, w = hr.shape[:2]
            if h != lq.shape[0] * scale or w != lq.shape[1] * scale:
                raise RuntimeError("Validation scale mismatch for {}".format(stem))
            bicubic = cv2.resize(lq, (w, h), interpolation=cv2.INTER_CUBIC)
            input_y = bgr2y(bicubic).astype(np.float32) / 255.0
            target_y = bgr2y(hr)
            tensor = torch.from_numpy(input_y[None, None, :, :]).float().to(device)
            output_y = model(tensor).cpu().numpy()[0, 0] * 255.0
            output_y = np.clip(output_y, 0, 255)
            psnrs.append(calculate_psnr(output_y, target_y, crop_border=scale))
            ssims.append(calculate_ssim(output_y, target_y, crop_border=scale))
    model.train()
    return float(np.mean(psnrs)), float(np.mean(ssims))


def save_network(path, model, iteration, best_psnr, best_ssim):
    torch.save({
        "iteration": iteration,
        "state_dict": model.state_dict(),
        "best_psnr": best_psnr,
        "best_ssim": best_ssim,
    }, path)


def save_training_state(path, model, optimizer, scheduler, iteration,
                        best_psnr, best_ssim, cuda):
    torch.save({
        "iteration": iteration,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_psnr": best_psnr,
        "best_ssim": best_ssim,
        "rng_state": capture_rng_state(cuda),
    }, path)


def load_training_state(path, model, optimizer, scheduler, device, cuda):
    state = load_checkpoint(path)
    required = ("iteration", "state_dict", "optimizer", "scheduler")
    missing = [key for key in required if key not in state]
    if missing:
        raise RuntimeError("Resume state is missing keys: {}".format(missing))
    model.load_state_dict(state["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(device)
    scheduler.load_state_dict(state["scheduler"])
    restore_rng_state(state.get("rng_state"), cuda)
    return (int(state["iteration"]), float(state.get("best_psnr", -1.0)),
            float(state.get("best_ssim", -1.0)))


def main():
    args = parse_args()
    if args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.cuda else "cpu")

    cudnn.enabled = False
    cudnn.benchmark = False
    cudnn.deterministic = True
    set_random_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    model_dir = os.path.join(args.save_dir, "models")
    state_dir = os.path.join(args.save_dir, "training_states")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "options.json"), "w") as handle:
        json.dump(vars(args), handle, indent=2, sort_keys=True)

    train_set = PairedVDSRDataset(
        args.hr_dir, args.lq_dir, scale=args.scale, gt_size=args.gt_size,
        use_hflip=True, use_rot=True,
        expected_pairs=args.expected_train_pairs)
    val_pairs = list_pairs(args.val_hr_dir, args.val_lq_dir)
    if args.expected_val_pairs and len(val_pairs) != args.expected_val_pairs:
        raise RuntimeError("Expected {} validation pairs, found {}".format(
            args.expected_val_pairs, len(val_pairs)))

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_kwargs = dict(
        dataset=train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
        pin_memory=args.cuda, worker_init_fn=seed_worker)
    try:
        training_loader = DataLoader(generator=generator, **loader_kwargs)
    except TypeError:
        # PyTorch 1.1 does not expose the DataLoader generator argument.
        training_loader = DataLoader(**loader_kwargs)

    model = Net().to(device)
    criterion = nn.L1Loss(reduction="mean").to(device)
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0)
    scheduler = IterationMultiStepScheduler(
        optimizer, milestones=args.milestones, gamma=args.gamma)

    start_iter, best_psnr, best_ssim = 0, -1.0, -1.0
    if args.resume:
        start_iter, best_psnr, best_ssim = load_training_state(
            args.resume, model, optimizer, scheduler, device, args.cuda)
        print("Resumed from iteration {}".format(start_iter), flush=True)

    print("Training pairs: {}, validation pairs: {}".format(
        len(train_set), len(val_pairs)), flush=True)
    print("Device: {}, cuDNN enabled: {}".format(
        device, cudnn.enabled), flush=True)
    print("Start iteration: {}, total iterations: {}".format(
        start_iter, args.total_iter), flush=True)

    data_iterator = iter(training_loader)
    running_loss, running_count = 0.0, 0
    start_time = time.time()
    model.train()

    for current_iter in range(start_iter + 1, args.total_iter + 1):
        try:
            input_y, target_y = next(data_iterator)
        except StopIteration:
            data_iterator = iter(training_loader)
            input_y, target_y = next(data_iterator)

        # Match the BasicSR milestone convention: the new LR is used at the
        # milestone iteration itself.
        scheduler.step(current_iter)
        input_y = input_y.to(device, non_blocking=args.cuda)
        target_y = target_y.to(device, non_blocking=args.cuda)

        optimizer.zero_grad()
        output_y = model(input_y)
        loss = criterion(output_y, target_y)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item())
        running_count += 1
        if current_iter % args.print_freq == 0:
            elapsed = time.time() - start_time
            mean_loss = running_loss / max(1, running_count)
            lr = optimizer.param_groups[0]["lr"]
            print("iter: {:7d}, lr: {:.3e}, l_pix: {:.6e}, time: {:.1f}s".format(
                current_iter, lr, mean_loss, elapsed), flush=True)
            append_csv(
                os.path.join(args.save_dir, "training_log.csv"),
                ["iteration", "lr", "l_pix", "elapsed_sec"],
                [current_iter, lr, mean_loss, elapsed])
            running_loss, running_count = 0.0, 0

        do_validation = args.val_freq > 0 and current_iter % args.val_freq == 0
        if do_validation:
            psnr, ssim = validate(model, val_pairs, args.scale, device)
            print("Validation iter {}: PSNR_Y={:.4f}, SSIM_Y={:.6f}".format(
                current_iter, psnr, ssim), flush=True)
            append_csv(
                os.path.join(args.save_dir, "validation_log.csv"),
                ["iteration", "psnr_y", "ssim_y"],
                [current_iter, psnr, ssim])
            if psnr > best_psnr:
                best_psnr, best_ssim = psnr, ssim
                save_network(
                    os.path.join(model_dir, "net_g_best.pth"), model,
                    current_iter, best_psnr, best_ssim)
                print("New best checkpoint at iteration {}".format(
                    current_iter), flush=True)

        do_save = args.save_freq > 0 and current_iter % args.save_freq == 0
        if do_save or current_iter == args.total_iter:
            save_network(
                os.path.join(model_dir, "net_g_{}.pth".format(current_iter)),
                model, current_iter, best_psnr, best_ssim)
            save_training_state(
                os.path.join(
                    state_dir, "{}.state".format(current_iter)),
                model, optimizer, scheduler, current_iter,
                best_psnr, best_ssim, args.cuda)
            print("Saved checkpoint at iteration {}".format(
                current_iter), flush=True)

    print("Training complete. Best PSNR_Y={:.4f}, SSIM_Y={:.6f}".format(
        best_psnr, best_ssim), flush=True)


if __name__ == "__main__":
    main()
