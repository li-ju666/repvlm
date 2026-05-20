import argparse
import os

import torch
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import Sphere
from torch.utils.data import DataLoader

from custom_datasets.embedding import EmbeddingDataset
from models import REPVLM
from utils import ema
from utils.seed import set_seed

import multiprocessing as mp
mp.set_start_method("fork", force=True)

torch.set_float32_matmul_precision("high")


def sample_t(x, mu=-0.8, sigma=0.8):
    device = x.device
    t = torch.sigmoid(mu + sigma * torch.randn(x.size(0), device=device))
    return t.clamp(min=1e-4, max=1 - 1e-4)


def main(args):
    device = torch.device("cuda")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    set_seed(args.seed)

    dataset = EmbeddingDataset(
        f"embeddings/{args.dataset}/image.pth",
        f"embeddings/{args.dataset}/text.pth",
    )

    val_size = int(0.01 * len(dataset))
    train_size = len(dataset) - val_size
    trainset, valset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    dataloader = DataLoader(
        trainset,
        batch_size=512,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        prefetch_factor=2,
        drop_last=True,
    )
    valloader = DataLoader(
        valset,
        batch_size=256,
        shuffle=False,
        num_workers=16,
        pin_memory=True,
        prefetch_factor=2,
    )

    model = REPVLM(emb_dim=args.emb_dim).to(device)

    ema_model = REPVLM(emb_dim=args.emb_dim).to(device)
    ema_model.load_state_dict(model.state_dict())
    for param in ema_model.parameters():
        param.detach_()
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, total_iters=int(1e4)
    )

    manifold = Sphere()
    path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=manifold)

    model.train()
    avg_loss = 0.0
    save_every = int(1e3)
    num_steps = int(4e5)
    step = 0

    for epoch in range(int(1e5)):
        for batch in dataloader:
            z_image, z_text = batch
            z_image, z_text = z_image.to(device), z_text.to(device)

            num_image = z_image.shape[0]
            num_text = z_text.shape[0]

            x1 = torch.cat([z_image, z_text], dim=0)
            x0 = torch.randn_like(x1)

            x0 = manifold.projx(x0)
            x1 = manifold.projx(x1)

            t = sample_t(x1)
            samples = path.sample(t=t, x_0=x0, x_1=x1)
            xt, target = samples.x_t, samples.dx_t

            y = torch.cat(
                [
                    torch.zeros(num_image, dtype=torch.long),
                    torch.ones(num_text, dtype=torch.long),
                ],
                dim=0,
            ).to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xt, t, y)
            loss = torch.pow(pred - target, 2).mean()
            loss.backward()
            optimizer.step()
            scheduler.step()

            ema_model = ema(model, ema_model, decay=0.9999)

            step += 1
            avg_loss += loss.detach().item()

            if step % save_every == 0:
                avg_loss /= save_every

                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for x_i, x_t in valloader:
                        x_i, x_t = x_i.to(device), x_t.to(device)
                        num_image = x_i.shape[0]
                        num_text = x_t.shape[0]

                        vx1 = torch.cat([x_i, x_t], dim=0)
                        vx0 = torch.randn_like(vx1)

                        vx0 = manifold.projx(vx0)
                        vx1 = manifold.projx(vx1)

                        vt = sample_t(vx1)
                        vsamples = path.sample(t=vt, x_0=vx0, x_1=vx1)
                        vxt, vtarget = vsamples.x_t, vsamples.dx_t

                        vy = torch.cat(
                            [
                                torch.zeros(num_image, dtype=torch.long),
                                torch.ones(num_text, dtype=torch.long),
                            ],
                            dim=0,
                        ).to(device)

                        vpred = ema_model(vxt, vt, vy)
                        vloss = torch.pow(vpred - vtarget, 2).mean()
                        val_loss += vloss.item()
                val_loss /= len(valloader)
                model.train()

                print(
                    f"Step {step}: train loss = {avg_loss:.6f}, val loss = {val_loss:.6f}",
                    flush=True,
                )
                avg_loss = 0.0

                save_path = f"checkpoints/{args.dataset}/repvlm/{args.seed}"
                os.makedirs(save_path, exist_ok=True)
                torch.save(ema_model.state_dict(), f"{save_path}/model.pth")

            if step >= num_steps:
                break
        if step >= num_steps:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--emb_dim", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main(args)
