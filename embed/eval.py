import argparse
import importlib
import os

import torch
from torch.utils.data import DataLoader
import open_clip

import multiprocessing as mp
mp.set_start_method("fork", force=True)
os.environ["TOKENIZERS_PARALLELISM"] = "true"


def get_collate_fn(preprocess, tokenizer):
    def collate_fn(batch):
        images = [item[0].convert("RGB") for item in batch]
        labels = torch.tensor([item[1] for item in batch])  # numerical labels

        images = torch.stack([preprocess(image) for image in images])
        return {"images": images, "labels": labels}

    return collate_fn


@torch.no_grad()
def main(dataset_name):
    device = f"cuda:{torch.cuda.device_count() - 1}"
    batch_size = 512

    # Load Model
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    tokenizer = open_clip.get_tokenizer('ViT-B-32')

    model = model.to(device)
    model.eval()

    module = importlib.import_module(f"custom_datasets.eval.{dataset_name}")
    dataset, cls_list = module.streaming_dataset()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        prefetch_factor=2,
        collate_fn=get_collate_fn(preprocess, tokenizer),
    )

    img_embs = []
    targets = []
    model.eval()

    for idx, batch in enumerate(dataloader):
        print(f"Processing batch {idx + 1}", flush=True)

        emb = model.encode_image(batch["images"].to(device))
        img_embs.append(emb.cpu())
        targets.append(batch["labels"].cpu())
    img_embs = torch.cat(img_embs, dim=0)
    img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
    targets = torch.cat(targets, dim=0)

    # construct prompt for each class
    prompts = [f"a photo of a {c.replace('_', ' ')}" for c in cls_list]

    print([prompts[0], prompts[1], prompts[2]])

    prompt_emb = model.encode_text(tokenizer(prompts).to(device))
    prompt_emb = prompt_emb / prompt_emb.norm(dim=-1, keepdim=True)

    save_path = f"embeddings/{dataset_name}/"
    os.makedirs(save_path, exist_ok=True)
    torch.save(img_embs, f"{save_path}/image.pth")
    torch.save(targets, f"{save_path}/target.pth")
    torch.save(prompt_emb, f"{save_path}/prompt.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=str, default="cifar100")
    args = parser.parse_args()

    dataset = args.dataset
    main(dataset)
