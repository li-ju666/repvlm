import webdataset as wds


def streaming_dataset():
    # Use braceexpand syntax for WebDataset
    path_pattern = "data/cifar100/{0..3}.tar"

    dataset = (
        wds.WebDataset(path_pattern, workersplitter=wds.split_by_worker)
        .decode("pil", handler=wds.warn_and_continue)
        .to_tuple("webp", "cls", handler=wds.warn_and_continue)
        # .map(lambda x: (x[0], x[1]))
    )
    # read the cls file to get the class names
    with open("data/cifar100/classnames.txt", "r") as f:
        cls_list = f.read().splitlines()
    return dataset, cls_list


if __name__ == "__main__":
    ds, cls_list = streaming_dataset()
    num_samples = 5
    for i, example in enumerate(ds):
        if i >= num_samples:
            break
        image, text = example
        image.save(f"sample_{i}.jpg")

    print(cls_list)
