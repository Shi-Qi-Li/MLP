import torch
import torch.nn as nn

from mlp.model.blocks import Conv1D


class HOIMotionEncoder(nn.Module):
    """Per-link geometry and articulation -> masked max pooling, concatenated with the hands' and
    the object's global motion and projected to the latent size."""

    def __init__(self, latent_dim, dropout, motion_dim=270, link_motion_dim=18, bps_dim=512,
                 geo_dim=64, link_dim=256, **kwargs):
        super().__init__()
        self.geometry_encoder = nn.Sequential(
            nn.Linear(bps_dim, link_dim), nn.GELU(), nn.Linear(link_dim, geo_dim))
        self.link_mlp = nn.Sequential(
            nn.Linear(geo_dim + link_motion_dim, link_dim), nn.GELU(), nn.Linear(link_dim, link_dim))
        self.embed_dim = link_dim + motion_dim
        self.drop = nn.Dropout(p=dropout)
        self.motion_proj = Conv1D(in_dim=self.embed_dim, out_dim=latent_dim)

    def forward(self, motion_feats, motion_masks, net_inps):
        link_feats = net_inps["link_feats"]  # [B, T, L, 18]
        link_masks = net_inps["link_masks"]  # [B, L]
        geometry = self.geometry_encoder(net_inps["link_bps"])  # [B, L, geo_dim]
        geometry = geometry.unsqueeze(1).expand(-1, link_feats.shape[1], -1, -1)
        links = self.link_mlp(torch.cat([geometry, link_feats], dim=-1))  # [B, T, L, link_dim]
        links = links.masked_fill(~link_masks[:, None, :, None], float("-inf")).amax(dim=2)

        feats = self.drop(torch.cat([links, motion_feats], dim=-1))
        return self.motion_proj(feats).unsqueeze(2)  # [B, T, 1, latent_dim]
