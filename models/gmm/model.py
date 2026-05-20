import math

import torch
from torch import nn


class GMM(nn.Module):
    def __init__(self, gmm_dir="checkpoints/cc/gmm/0"):
        super().__init__()
        self._load_gmm(gmm_dir)

    def _load_gmm(self, gmm_dir):
        """Load separate GMMs for image and text modalities."""
        # device = self.device_str

        image_gmm = torch.load(f"{gmm_dir}/image.pth")
        text_gmm = torch.load(f"{gmm_dir}/text.pth")

        # Image GMM parameters
        self.register_buffer("image_means", image_gmm["cluster_means"])
        self.register_buffer("image_vars", image_gmm["cluster_variances"])
        K = self.image_means.shape[0]
        self.register_buffer(
            "image_log_pi", torch.full((K,), -math.log(K))
        )

        # Text GMM parameters
        self.register_buffer("text_means", text_gmm["cluster_means"])
        self.register_buffer("text_vars", text_gmm["cluster_variances"])
        K_t = self.text_means.shape[0]
        self.register_buffer(
            "text_log_pi", torch.full((K_t,), -math.log(K_t))
        )

    def _gmm_log_prob(self, z, mu, var, log_pi):
        D = z.shape[1]
        inv_var = 1.0 / var

        term1 = z.pow(2) @ inv_var.T
        term2 = z @ (mu * inv_var).T
        term3 = (mu.pow(2) * inv_var).sum(dim=1)
        dist = term1 - 2.0 * term2 + term3.unsqueeze(0)

        log_det = var.log().sum(dim=1)
        log_prob = -0.5 * (D * math.log(2 * math.pi) + log_det + dist)
        log_p = torch.logsumexp(log_prob + log_pi, dim=1)

        return log_p

    def adapt_image(self, z_i):
        log_p = self._gmm_log_prob(
            z_i, self.image_means, self.image_vars, self.image_log_pi
        )
        z_i_norm = z_i / z_i.norm(dim=-1, keepdim=True)
        return z_i_norm, -log_p

    def adapt_text(self, z_t):
        log_p = self._gmm_log_prob(
            z_t, self.text_means, self.text_vars, self.text_log_pi
        )
        return z_t, -log_p

    def load_precompute(self, path):
        self._load_gmm(path)


if __name__ == "__main__":
    model = GMM(gmm_dir="gmm/cc", device="cuda")

    dim = 512
    z_i = torch.randn(4, dim, device="cuda")
    z_t = torch.randn(4, dim, device="cuda")

    with torch.no_grad():
        v_i, log_p_i = model.adapt_image(z_i)
        v_t, log_p_t = model.adapt_text(z_t)

    print(f"Image: {v_i.shape}, log_p: {log_p_i.shape}")
    print(f"Text:  {v_t.shape}, log_p: {log_p_t.shape}")
