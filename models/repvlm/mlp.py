import torch
import torch.nn as nn
import math

class TimestepEmbedder(nn.Module):
    """
    Standard sinusoidal timestep embedding
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)

class ResBlock(nn.Module):
    """
    A Residual Block that mixes data and time information.
    """
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.linear1 = nn.Linear(channels, channels)
        self.act = nn.SiLU()
        self.norm2 = nn.LayerNorm(channels)
        self.linear2 = nn.Linear(channels, channels)
        
        # Scale and Shift for time conditioning (AdaGN equivalent for MLPs)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 2 * channels)
        )

    def forward(self, x, t_emb):
        # 1. Regulate time embedding
        scale, shift = self.adaLN_modulation(t_emb).chunk(2, dim=1)
        
        # 2. First Linear Block
        h = self.norm1(x)
        h = h * (1 + scale) + shift # Inject time info
        h = self.act(h)
        h = self.linear1(h)
        
        # 3. Second Linear Block
        h = self.act(self.norm2(h))
        h = self.linear2(h)
        
        return x + h # Skip connection

class MLP(nn.Module):
    def __init__(
        self, 
        input_dim=512, 
        hidden_dim=768, 
        depth=8,
        num_classes=2, 
    ):
        super().__init__()
        
        # 1. Projection from input to hidden width
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 2. Time & Label Embedding
        self.t_embedder = TimestepEmbedder(hidden_dim)
        self.y_embedder = nn.Embedding(num_classes, hidden_dim)
        self.num_classes = num_classes

        # 3. Deep ResNet Backbone
        self.blocks = nn.ModuleList([
            ResBlock(hidden_dim) for _ in range(depth)
        ])
        
        # 4. Final Norm & Output Projection
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize output projection to zero for stability
        nn.init.constant_(self.output_proj.weight, 0)
        nn.init.constant_(self.output_proj.bias, 0)

    def forward(self, x, t, y):
        """
        x: (Batch, 512)
        t: (Batch,)
        y: (Batch,)
        """
        # Embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb # Combine time and label info

        # Main Network
        h = self.input_proj(x)
        
        for block in self.blocks:
            h = block(h, c)
            
        h = self.final_norm(h)
        return self.output_proj(h)

# --- Test ---
if __name__ == "__main__":
    model = MLP()
    x = torch.randn(4, 512)
    t = torch.rand(4)
    y = torch.randint(0, 2, (4,))
    
    out = model(x, t, y)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel()/1e6 for p in model.parameters()):.2f}M")