import torch
from torch import nn


class CONFORMITY(nn.Module):
    def __init__(self, path="checkpoints/cc/conformity/0"):
        super().__init__()
        self.load_precompute(path)

    def load_precompute(self, path):
        img_mean = torch.load(f"{path}/image.pth")
        txt_mean = torch.load(f"{path}/text.pth")
        img_mean = img_mean.unsqueeze(0)
        txt_mean = txt_mean.unsqueeze(0)

        self.register_buffer("img_mean", img_mean)
        self.register_buffer("txt_mean", txt_mean)

    # applications
    def adapt_image(self, z_i):
        # normalize
        z_i = z_i / torch.norm(z_i, dim=-1, keepdim=True)
        # uncertainty estimation: using cosine similarity
        unc = torch.cosine_similarity(z_i, self.img_mean, dim=-1)
        return z_i, -unc

    def adapt_text(self, z_t):
        # normalize
        z_t = z_t / torch.norm(z_t, dim=-1, keepdim=True)
        # uncertainty estimation: using cosine similarity
        unc = torch.cosine_similarity(z_t, self.txt_mean, dim=-1)
        return z_t, -unc


if __name__ == "__main__":
    model = CONFORMITY()
    dim = 512
    x_i = torch.randn(4, dim).to("cuda")

    v_i, unc_i = model.adapt_image(x_i)
    v_t, unc_t = model.adapt_text(x_i)
    print(v_i.shape)
    print(v_t.shape)
    print(unc_i.shape)
    print(unc_t.shape)
