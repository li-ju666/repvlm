import argparse
import importlib
import json
import os

import torch
from torch.utils.data import DataLoader
from utils.seed import set_seed
import open_clip

import multiprocessing as mp

mp.set_start_method("fork", force=True)
os.environ["TOKENIZERS_PARALLELISM"] = "true"

DEVICE = f"cuda:{torch.cuda.device_count() - 1}"


def get_collate_fn(preprocess, tokenizer):
    def collate_fn(batch):
        images = [item[0].convert("RGB") for item in batch]
        labels = torch.tensor([item[1] for item in batch])  # numerical labels

        images = torch.stack([preprocess(image) for image in images])
        return {"images": images, "labels": labels}

    return collate_fn


@torch.no_grad()
def main(eval_ds, seed, uncer_levels):
    num_samples = 10
    set_seed(seed)

    # model and processor
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    tokenizer = open_clip.get_tokenizer('ViT-B-32')

    for k, v in model.named_modules():
        # check if has dropout attribute
        if hasattr(v, "dropout"):
            v.dropout = 0.2
            print(f"Set dropout for {k} to {v.dropout}")
    model = model.to(DEVICE)
    model.train()

    # load dataset
    ds_func = importlib.import_module(f"custom_datasets.eval.{eval_ds}")
    dataset, cls_list = ds_func.streaming_dataset()

    dataloader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=3,
        pin_memory=True,
        collate_fn=get_collate_fn(preprocess, tokenizer),
    )

    # compute uncertainty for image embeddings
    all_img_embs_batches = []
    # Iterate through the dataloader only ONCE
    for i, batch in enumerate(dataloader):
        print(f"Processing batch {i + 1}", flush=True)
        # Get all Monte Carlo samples for the current batch
        batch_samples = []
        for n in range(num_samples):
            img_emb = model.encode_image(batch["images"].to(DEVICE))
            img_emb /= img_emb.norm(dim=-1, keepdim=True)
            batch_samples.append(img_emb)

        # Stack samples for this batch [num_samples, batch_size, D]
        # and move to CPU to free GPU memory for the next batch.
        all_img_embs_batches.append(torch.stack(batch_samples, dim=0).cpu())

    # Concatenate results from all batches along the batch dimension
    all_img_embs = torch.cat(all_img_embs_batches, dim=1)  # [num_samples, N, D]
    uncer_img_embs = all_img_embs.std(dim=0).mean(dim=-1)  # [N]

    # compute uncertainty for the text embeddings
    # 1. Get the mapping from the dataset
    # 4. Now, create prompts from this correctly ordered list
    prompts = [f"a photo of a {c.replace('_', ' ')}" for c in cls_list]
    prompt_input = tokenizer(prompts).to(DEVICE)
    # evaluate the uncertainty of the text embeddings with MC Dropout
    all_text_embs = []
    for n in range(num_samples):
        print(f"Sample {n + 1}/{num_samples}", flush=True)
        text_emb = model.encode_text(prompt_input)
        text_emb /= text_emb.norm(dim=-1, keepdim=True)
        all_text_embs.append(text_emb.cpu())
    all_text_embs = torch.stack(all_text_embs, dim=0)  # [num_samples, C, D]
    uncer_text_embs = all_text_embs.std(dim=0).mean(dim=-1)  # [C]

    img_embs = torch.load(f"embeddings/{eval_ds}/image.pth").to(DEVICE)
    text_embs = torch.load(f"embeddings/{eval_ds}/prompt.pth").to(DEVICE)
    targets = torch.load(f"embeddings/{eval_ds}/target.pth").to(DEVICE)

    from eval.unc_rmv import i2t_acc

    i2t_accs = i2t_acc(
        img_embs, uncer_img_embs, text_embs, uncer_text_embs, targets, uncer_levels
    )

    # save the results
    duplicates = [
        "cc",
        "datacomp",
        "laion",
    ]
    for duplicate in duplicates:
        result_dir = f"results/cls/{eval_ds}/{duplicate}/mcdo"
        os.makedirs(result_dir, exist_ok=True)
        with open(f"{result_dir}/{seed}.json", "w") as f:
            json.dump({"i2t": i2t_accs}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_ds", type=str, default="cifar100")
    parser.add_argument("--uncer_levels", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main(args.eval_ds, args.seed, args.uncer_levels)
