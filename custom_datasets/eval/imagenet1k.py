import webdataset as wds


def streaming_dataset():
    # Use braceexpand syntax for WebDataset
    path_pattern = "data/imagenet1k/{0..6}.tar"

    dataset = (
        wds.WebDataset(path_pattern, workersplitter=wds.split_by_worker)
        .decode("pil", handler=wds.warn_and_continue)
        .to_tuple("jpg", "cls", handler=wds.warn_and_continue)
    )
    # read the cls file to get the class names
    with open("data/imagenet1k/classnames.txt", "r") as f:
        cls_list = f.read().splitlines()
    return dataset, cls_list


if __name__ == "__main__":
    ds = streaming_dataset()
    num_samples = 5
    for i, example in enumerate(ds):
        if i >= num_samples:
            break
        image, text = example
        image.save(f"sample_{i}.jpg")
        print(text + "\n")
