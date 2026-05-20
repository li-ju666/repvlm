import argparse
import importlib
import os
import open_clip
import torch
from torch.utils.data import DataLoader

import multiprocessing as mp
mp.set_start_method("fork", force=True)

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def get_collate_fn(preprocess, tokenizer):
    def collate_fn(batch):
        images = [item[0].convert("RGB") for item in batch]
        texts = [item[1] for item in batch]

        images = torch.stack([preprocess(image) for image in images])
        texts = tokenizer(texts)
        return {"images": images, "texts": texts}

    return collate_fn


@torch.no_grad()
def main(dataset_name):
    device = "cuda"
    batch_size = 512

    # Load Model
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    tokenizer = open_clip.get_tokenizer('ViT-B-32')

    model = model.to(device)
    model.eval()

    # Prep Paths
    save_dir = f"embeddings/{dataset_name}"
    os.makedirs(save_dir, exist_ok=True)

    # Dataset & Loader
    module = importlib.import_module(f"custom_datasets.proxy.{dataset_name}")
    dataset = module.streaming_dataset()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=5,
        collate_fn=get_collate_fn(preprocess, tokenizer),
        prefetch_factor=2,
    )

    img_embs, txt_embs = [], []
    print(f"Starting extraction for {dataset_name}...")

    model.eval()
    batch_idx = 0
    for inputs in dataloader:
        print(f"Batch index: {batch_idx}", flush=True)
        batch_idx += 1

        inputs = {k: v.to(device) for k, v in inputs.items()}

        img_embeds = model.encode_image(inputs["images"])
        txt_embeds = model.encode_text(inputs["texts"])

        img_embs.append(img_embeds.cpu())
        txt_embs.append(txt_embeds.cpu())

    img_embs = torch.cat(img_embs)
    txt_embs = torch.cat(txt_embs)

    # normalize
    img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
    txt_embs = txt_embs / txt_embs.norm(dim=-1, keepdim=True)

    print(img_embs.shape, txt_embs.shape)

    torch.save(img_embs, f"{save_dir}/image.pth")
    torch.save(txt_embs, f"{save_dir}/text.pth")

    print("Extraction Complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=str)
    args = parser.parse_args()

    main(args.dataset)
