import webdataset as wds


def streaming_dataset():
    path_pattern = "data/datacomp/shard_0000{00..99}.tar"

    dataset = (
        wds.WebDataset(path_pattern, workersplitter=wds.split_by_worker)
        .decode("pil", handler=wds.warn_and_continue)
        .to_tuple("jpg", "txt", handler=wds.warn_and_continue)
        .select(is_valid_image)
    )
    return dataset


def is_valid_image(sample):
    img = sample[0]
    w, h = img.size
    return w >= 10 and h >= 10


if __name__ == "__main__":
    ds = streaming_dataset()
    for i, example in enumerate(ds):
        # print(example.keys())
        if i >= 10:
            break
        example[0].save(f"{i}.png")
        print(example[1])
