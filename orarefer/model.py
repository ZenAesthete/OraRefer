"""Segmentation-guided image model of OraRefer.

A DINOv2 ViT-B/14 encoder, fine-tuned end to end, feeds a DPT decoder that reassembles four encoder blocks into a
dense map segmenting background, mouth and lesion. Inside the decoder, region-affinity attention (RAA) aggregates
each reassembled token over its 3x3 neighbourhood with learned affinity weights. The classifier head receives the
class token c, the mean token, the lesion-weighted token mean and the predicted lesion mass, so the class decision
is conditioned on the predicted lesion. A second classifier head on the last class token and an intermediate
decoder output carry the auxiliary losses. param_groups applies layer-wise learning-rate decay to the encoder.
"""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model


def load_backbone(cfg, tiny=False):
    if tiny:
        return Dinov2Model(Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                                        intermediate_size=128, image_size=cfg.img_size, patch_size=14))
    return Dinov2Model.from_pretrained(cfg.backbone, revision=cfg.backbone_revision).float()


class RegionAffinityAttention(nn.Module):
    def __init__(self, dim, k=3, hidden=16):
        super().__init__()
        self.k = k
        self.affinity_mlp = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.norm = nn.LayerNorm(dim)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, D, H, W = x.shape
        pad = self.k // 2
        patches = F.unfold(F.pad(x, (pad,) * 4, mode="replicate"), kernel_size=self.k).view(B, D, self.k ** 2, H, W)
        dist = ((patches - x.unsqueeze(2)) ** 2).sum(1) / D
        alpha = F.softmax(self.affinity_mlp(dist.unsqueeze(-1)).squeeze(-1), dim=1)
        weighted = (patches * alpha.unsqueeze(1)).sum(2)
        tok, wt = x.flatten(2).transpose(1, 2), weighted.flatten(2).transpose(1, 2)
        out = tok + self.gamma * (self.norm(wt) - tok)
        return out.transpose(1, 2).reshape(B, D, H, W), alpha


class Reassemble(nn.Module):
    def __init__(self, dim, out_ch, scale, feat, raa_k):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.proj = nn.Conv2d(dim, out_ch, 1)
        self.raa = RegionAffinityAttention(out_ch, raa_k)
        if scale == 4:
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, 4, stride=4)
        elif scale == 2:
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, 2, stride=2)
        elif scale == 1:
            self.resample = nn.Identity()
        else:
            self.resample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)
        self.rn = nn.Conv2d(out_ch, feat, 3, padding=1, bias=False)

    def forward(self, h, n_prefix, gh, gw):
        cls, pt = h[:, :1], h[:, n_prefix:]
        pt = self.readout(torch.cat([pt, cls.expand_as(pt)], -1))
        x = self.proj(pt.transpose(1, 2).reshape(pt.shape[0], -1, gh, gw))
        x, alpha = self.raa(x)
        return self.rn(self.resample(x)), alpha


class RCU(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f)
        self.c2, self.b2 = nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f)

    def forward(self, x):
        o = self.b1(self.c1(F.relu(x)))
        return x + self.b2(self.c2(F.relu(o)))


class FusionBlock(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.rcu1, self.rcu2, self.out = RCU(f), RCU(f), nn.Conv2d(f, f, 1)

    def forward(self, x, skip=None, size=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + self.rcu1(skip)
        x = self.rcu2(x)
        if size is not None:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(x)


class OraReferNet(nn.Module):
    def __init__(self, cfg, tiny=False):
        super().__init__()
        self.backbone = load_backbone(cfg, tiny)
        bc = self.backbone.config
        self.dim, self.depth, self.patch = bc.hidden_size, bc.num_hidden_layers, bc.patch_size
        self.n_prefix = 1 + int(getattr(bc, "num_register_tokens", 0) or 0)
        L = self.depth
        self.layers = list(cfg.reassemble_layers) if not tiny else [L // 4, L // 2, 3 * L // 4, L]
        D, Fd, K, S = self.dim, cfg.decoder_dim, cfg.num_classes, len(cfg.seg_classes)
        outs = [max(8, D // 8), max(8, D // 4), max(8, D // 2), D]
        self.reassemble = nn.ModuleList([Reassemble(D, o, s, Fd, cfg.raa_kernel) for o, s in zip(outs, (4, 2, 1, 0.5))])
        self.fusion = nn.ModuleList([FusionBlock(Fd) for _ in range(4)])
        self.seg_head = nn.Sequential(nn.Conv2d(Fd, Fd // 2, 3, padding=1, bias=False), nn.BatchNorm2d(Fd // 2),
                                      nn.ReLU(inplace=True), nn.Conv2d(Fd // 2, S, 1))
        self.aux_head = nn.Conv2d(Fd, S, 1)
        self.cls_aux = nn.Sequential(nn.Linear(D, 64), nn.ReLU(inplace=True), nn.Linear(64, K))
        pin = 3 * D + 1
        self.p1, self.p2 = cfg.head_dropout
        self.cls_mlp1 = nn.Sequential(nn.LayerNorm(pin), nn.Linear(pin, 512), nn.GELU())
        self.cls_mlp2 = nn.Sequential(nn.Linear(512, 128), nn.GELU())
        self.cls_out = nn.Linear(128, K)
        self.proj_head = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 128))

    def forward(self, x, valid=None):
        B, _, H, W = x.shape
        gh, gw = H // self.patch, W // self.patch
        out = self.backbone(pixel_values=x, output_hidden_states=True)
        hs, last = out.hidden_states, out.last_hidden_state
        cls_last = last[:, 0]
        feats, alphas = [], []
        for li, re_ in zip(self.layers, self.reassemble):
            f, a = re_(hs[li], self.n_prefix, gh, gw)
            feats.append(f)
            alphas.append(a)
        p = self.fusion[3](feats[3], size=feats[2].shape[-2:])
        p = self.fusion[2](p, feats[2], size=feats[1].shape[-2:])
        p = self.fusion[1](p, feats[1], size=feats[0].shape[-2:])
        p = self.fusion[0](p, feats[0])
        seg = F.interpolate(self.seg_head(p), size=(H, W), mode="bilinear", align_corners=False)
        seg_aux = F.interpolate(self.aux_head(feats[3]), size=(H, W), mode="bilinear", align_corners=False)
        if valid is None:
            valid = x.new_ones(B, 1, H, W)
        valid = valid.float().view(B, 1, H, W)
        lesion_prob = F.softmax(seg.float(), 1)[:, 2:3]
        v_g = F.adaptive_avg_pool2d(valid, (gh, gw))
        lp_g = F.adaptive_avg_pool2d(lesion_prob * valid, (gh, gw))
        tok = last[:, self.n_prefix:].float().transpose(1, 2).reshape(B, self.dim, gh, gw)
        vs = v_g.sum((2, 3)).clamp_min(1e-6)
        mean_tok = (tok * v_g).sum((2, 3)) / vs
        lesion_tok = (tok * lp_g).sum((2, 3)) / lp_g.sum((2, 3)).clamp_min(1e-6)
        mass = lp_g.sum((2, 3)) / vs
        pooled = torch.cat([cls_last.float(), mean_tok, lesion_tok, mass], 1)
        h1 = self.cls_mlp1(pooled)
        logits = self.cls_out(F.dropout(self.cls_mlp2(F.dropout(h1, self.p1, self.training)), self.p2, self.training))
        lesion_frac = (lesion_prob * valid).sum((2, 3)).squeeze(1) / valid.sum((2, 3)).squeeze(1).clamp_min(1.0)
        return {"seg": seg, "seg_aux": seg_aux, "cls": logits, "cls_aux": self.cls_aux(cls_last),
                "proj": F.normalize(self.proj_head(h1), dim=-1), "affinity": alphas, "pooled": pooled,
                "lesion_frac": lesion_frac}

    def head_from_pooled(self, pooled, mc=False):
        h1 = self.cls_mlp1(pooled)
        on = self.training or mc
        return self.cls_out(F.dropout(self.cls_mlp2(F.dropout(h1, self.p1, on)), self.p2, on))


def build_model(cfg, tiny=False):
    return OraReferNet(cfg, tiny)


def param_groups(model, cfg):
    groups = {}
    no_decay_keys = ("cls_token", "register_tokens", "mask_token", "position_embeddings", "gamma", "lambda1")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or name.endswith(".bias") or any(k in name for k in no_decay_keys)
        if name.startswith("backbone."):
            m = re.search(r"\.layer\.(\d+)\.", name)
            li = int(m.group(1)) + 1 if m else (0 if "embeddings" in name else model.depth + 1)
            lr = cfg.base_lr * cfg.backbone_lr_mult * cfg.layer_decay ** (model.depth + 1 - li)
            key = f"backbone{li}"
        else:
            lr, key = cfg.base_lr, "head"
        key += "_nowd" if no_wd else "_wd"
        g = groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": 0.0 if no_wd else cfg.weight_decay,
                                    "name": key})
        g["params"].append(p)
    return list(groups.values())
