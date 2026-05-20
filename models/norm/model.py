import torch
from torch import nn


class NORM(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x_i, t, y):
        return self.adapt_image(x_i)

    # applications
    def adapt_image(self, z_i):
        # uncertainty estimation
        unc = 1 / torch.norm(z_i, dim=-1, keepdim=False)
        # normalize
        z_i = z_i / torch.norm(z_i, dim=-1, keepdim=True)
        return z_i, unc

    def adapt_text(self, z_t):
        return self.adapt_image(z_t)


if __name__ == "__main__":
    model = NORM()
    dim = 512
    x_i = torch.randn(4, dim)
    t = torch.rand((4,))
    y = torch.zeros(4, dtype=torch.long)
    v_i, log_p = model(x_i, t, y)
    print(v_i.shape)
    print(log_p.shape)
