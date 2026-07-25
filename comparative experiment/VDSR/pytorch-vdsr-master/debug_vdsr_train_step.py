import argparse
import os

import torch
import torch.nn as nn

from dataset import DatasetFromHdf5
from vdsr import Net


def main():
    parser = argparse.ArgumentParser(description="Run one VDSR training step for debugging.")
    parser.add_argument("--train_h5", required=True)
    parser.add_argument("--batchSize", type=int, default=8)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpus", default="0")
    args = parser.parse_args()

    if args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    print("torch:", torch.__version__, flush=True)
    print("cuda available:", torch.cuda.is_available(), flush=True)
    print("cudnn enabled:", torch.backends.cudnn.enabled, flush=True)

    print("loading dataset", flush=True)
    dataset = DatasetFromHdf5(args.train_h5)
    print("dataset length:", len(dataset), flush=True)

    print("building dataloader", flush=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batchSize, shuffle=True, num_workers=0)

    print("fetching one batch", flush=True)
    x, y = next(iter(loader))
    print("batch:", x.shape, y.shape, x.min().item(), x.max().item(), flush=True)

    print("building model", flush=True)
    model = Net()
    criterion = nn.MSELoss(reduction="sum")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    if args.cuda:
        print("moving to cuda", flush=True)
        model = model.cuda()
        criterion = criterion.cuda()
        x = x.cuda()
        y = y.cuda()

    print("forward", flush=True)
    out = model(x)
    print("out:", out.shape, out.min().item(), out.max().item(), flush=True)

    print("loss", flush=True)
    loss = criterion(out, y)
    print("loss:", loss.item(), flush=True)

    print("backward", flush=True)
    optimizer.zero_grad()
    loss.backward()

    print("clip and step", flush=True)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.4)
    optimizer.step()
    print("debug step OK", flush=True)


if __name__ == "__main__":
    main()
