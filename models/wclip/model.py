import torch
from torch import nn


class WCLIP(nn.Module):
    def __init__(self, path="checkpoints/cc/wclip/0"):
        super().__init__()
        self.load_precompute(path)

    def load_precompute(self, path):
        for modality in ["image", "text"]:
            w_mat = torch.load(f"{path}/w_mat_{modality}.pt")
            mean_feature = torch.load(f"{path}/mean_{modality}.pt").unsqueeze(0)

            self.register_buffer(f"w_mat_{modality}", w_mat)
            self.register_buffer(f"mean_feature_{modality}", mean_feature)
        self.N = self.mean_feature_image.shape[1]

    # applications
    def adapt_image(self, z_i):
        # uncertainty estimation
        w_z_i = z_i - self.mean_feature_image
        w_z_i = torch.matmul(w_z_i, self.w_mat_image)
        log_p = -0.5 * (
            self.N * torch.log(torch.tensor(2 * torch.pi, device=z_i.device))
            + torch.sum(w_z_i**2, dim=-1)
        )

        # normalize
        z_i = z_i / torch.norm(z_i, dim=-1, keepdim=True)
        return z_i, -log_p

    def adapt_text(self, z_t):
        # uncertainty estimation
        w_z_t = z_t - self.mean_feature_text
        w_z_t = torch.matmul(w_z_t, self.w_mat_text)
        log_p = -0.5 * (
            self.N * torch.log(torch.tensor(2 * torch.pi, device=z_t.device))
            + torch.sum(w_z_t**2, dim=-1)
        )
        return z_t, -log_p
