import torch
import torch.nn as nn
import numpy as np
from typing import Literal, Optional, Tuple, Union
from grasp_pose_predictor.ffh_cvae import ResBlock
from torch.nn.modules.activation import MultiheadAttention

class BpsSamplerModel(nn.Module):
    """Motivated by DexDiffuser: https://arxiv.org/pdf/2402.02989
    It takes three inputs: fO, gt, and t and outputs εˆt for grasp denoising.
    Its input fO is processed into a key-value pair while gt at time t is processed into a query using a self-attention block.
    The key-value-query triplet is then embedded using a crossattention block and used to compute ε
    """

    def __init__(self, n_pts: int, grasp_dim: int, d_model: int = 128,\
                virtual_seq_len: int = 4, num_timesteps: int = 1000) -> None:
        """Attention needs a seq_len dimension, but the input doesn't have it, so we create a virtual seq_len dimension"""
        super().__init__()
        self.n_pts = n_pts
        self.grasp_dim = grasp_dim
        self.d_model = d_model
        self.virtual_seq_len = virtual_seq_len
        S = virtual_seq_len

        # Grasp self attention
        self.resblock = ResBlock(grasp_dim + 1, d_model * S)
        self.sa_fc_query = nn.Linear(d_model, d_model)
        self.sa_fc_key = nn.Linear(d_model, d_model)
        self.sa_fc_value = nn.Linear(d_model, d_model)
        self.self_attention = MultiheadAttention(
            embed_dim=d_model, num_heads=8, batch_first=False
        )

        # Grasp-BPS cross attention
        self.ca_fc_key = nn.Linear(n_pts, d_model * S)
        self.ca_fc_value = nn.Linear(n_pts, d_model * S)
        self.cross_attention = MultiheadAttention(
            embed_dim=d_model, num_heads=8, batch_first=False
        )

        self.fc_out = nn.Linear(d_model * S, grasp_dim)
        self.num_timesteps = num_timesteps

    def forward(
        self, f_O: torch.Tensor, g_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        B = f_O.shape[0]
        S = self.virtual_seq_len
        assert f_O.shape == (
            B,
            self.n_pts,
        ), f"Expected shape ({B}, {self.n_pts}), got {f_O.shape}"
        assert g_t.shape == (
            B,
            self.grasp_dim,
        ), f"Expected shape ({B}, {self.grasp_dim}), got {g_t.shape}"
        assert t.shape == (
            B,
            1,
        ), f"Expected shape ({B}, 1), got {t.shape}"

        # Grasp self attention
        x = torch.cat([g_t, t], dim=-1)
        x = self.resblock(x).reshape(B, S, self.d_model).permute(1, 0, 2)
        sa_query = self.sa_fc_query(x)
        sa_key = self.sa_fc_key(x)
        sa_value = self.sa_fc_value(x)
        ca_query, _ = self.self_attention(key=sa_key, value=sa_value, query=sa_query)
        assert ca_query.shape == (
            S,
            B,
            self.d_model,
        ), f"Expected shape ({S}, {B}, {self.d_model}), got {ca_query.shape}"

        # Grasp-BPS cross attention
        ca_key = self.ca_fc_key(f_O).reshape(B, S, self.d_model).permute(1, 0, 2)
        ca_value = self.ca_fc_value(f_O).reshape(B, S, self.d_model).permute(1, 0, 2)
        eps, _ = self.cross_attention(key=ca_key, value=ca_value, query=ca_query)
        assert eps.shape == ( S, B,
            self.d_model,
        ), f"Expected shape ({S}, {B}, {self.d_model}), got {eps.shape}"

        # Output
        eps = eps.permute(1, 0, 2).reshape(B, self.d_model * S)
        eps = self.fc_out(eps)
        assert eps.shape == (
            B,
            self.grasp_dim,
        ), f"Expected shape ({B}, {self.grasp_dim}), got {eps.shape}"

        return eps

def sample(model: nn.Module, xT: torch.Tensor, cond: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
    model.eval()

    with torch.no_grad():
        x = _sample(model, xT, cond, betas, last=True)
        assert isinstance(x, torch.Tensor), f"Expected torch.Tensor, got {type(x)}"
        x = x.to(xT.device)
        return x

def _sample(
    model: nn.Module,
    x: torch.Tensor,
    cond: torch.Tensor,
    betas: torch.Tensor,
    last: bool = True,
    skip_type: Literal["uniform", "quad"] = "quad",
    skip: int = 1,
    timesteps: int = 1000,
    eta: float = 0.0):
    if skip_type == "uniform":
        seq = range(0, timesteps, skip)
    elif skip_type == "quad":
        seq = np.linspace(0, np.sqrt(timesteps * 0.8), timesteps) ** 2
        seq = [int(s) for s in list(seq)]
    else:
        raise NotImplementedError

    xs, x0_preds = generalized_steps(x, cond, seq, model, betas, eta=eta)

    if last:
        return xs[-1]
    return xs, x0_preds

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1)
    return a

def generalized_steps(x, cond, seq, model, b, eta):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xs[-1].to("cuda")
            et = model(g_t=xt, f_O=cond, t=t.float().view(-1, 1))
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_preds.append(x0_t.to("cpu"))
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1**2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next.to("cpu"))

    return xs, x0_preds


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "-" * 80)
    print("Testing BpsSampler...")
    print("-" * 80)
    # (e.g. 16 for pose, 16 for preshape, 16 for grasp)
    ONE_POINT_DIM = 16 + 16 + 16
    bps_sampler = BpsSamplerModel(
        n_pts=4096, grasp_dim=ONE_POINT_DIM, d_model=128, virtual_seq_len=4
    ).to(device)
    batch_size = 20
    # encoding of the object 
    f_O = torch.rand(batch_size, 4096, device=device)
    # grasp encoding
    g_t = torch.rand(batch_size, ONE_POINT_DIM, device=device)
     
    t = torch.rand(batch_size, 1, device=device)

    output = bps_sampler(f_O=f_O, g_t=g_t, t=t)
    print(f"Output shape: {output.shape}")


if __name__ == "__main__":
    main()
