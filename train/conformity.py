import os

import torch


def main(dataset_name: str, seed: int):
    # -----------------------------------
    # File Paths
    # -----------------------------------
    img_mean_name = f"checkpoints/{dataset_name}/conformity/{seed}/image.pth"
    txt_mean_name = f"checkpoints/{dataset_name}/conformity/{seed}/text.pth"

    # make directory
    os.makedirs(f"checkpoints/{dataset_name}/conformity/{seed}", exist_ok=True)

    # read from file
    all_image_features = torch.load(f"embeddings/{dataset_name}/image.pth")
    all_text_features = torch.load(f"embeddings/{dataset_name}/text.pth")

    # Compute the mean of all image features
    mean_features = all_image_features.mean(dim=0)
    torch.save(mean_features, img_mean_name)  # Save mean features

    # Compute the mean of all text features
    mean_features = all_text_features.mean(dim=0)
    torch.save(mean_features, txt_mean_name)  # Save mean features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cc")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.dataset, args.seed)
