"""Training losses of OraRefer.

L = L_seg + lam_cls L_cls + lam_con L_con + lam_raa L_raa + L_aux, where
- L_seg: cross-entropy + Tversky (alpha_T, beta_T) + lam_boundary * lesion-boundary loss;
- L_cls: label-smoothed cross-entropy of the classifier;
- L_con: supervised contrastive loss on the projected pooled features;
- L_raa: mean RAA affinity between neighbours on opposite sides of an annotated lesion boundary;
- L_aux: cross-entropy of the intermediate decoder output and of the second classifier head (both decaying
  linearly to zero over training), plus a term tying the healthy-class probability to the predicted lesion area.
Segmentation targets use 0 background, 1 mouth, 2 lesion and 255 for ignored (padding) pixels.
"""
import torch
import torch.nn.functional as F

IGNORE = 255
LESION = 2
HEALTHY = 0


def _weights(seg, valid):
    return (valid.bool() & (seg != IGNORE)).float()


def tversky_loss(logits, seg, w, alpha=0.3, beta=0.7, eps=1e-6):
    probs = F.softmax(logits.float(), 1)
    target = seg.clone()
    target[seg == IGNORE] = 0
    oh = F.one_hot(target.long(), logits.shape[1]).permute(0, 3, 1, 2).float()
    w = w.unsqueeze(1)
    tp = (w * probs * oh).sum((2, 3))
    fp = (w * probs * (1 - oh)).sum((2, 3))
    fn = (w * (1 - probs) * oh).sum((2, 3))
    return (1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


def boundary_loss(logits, seg, w):
    pred = F.softmax(logits.float(), 1)[:, LESION]
    gt = (seg == LESION).float().unsqueeze(1)
    k = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=logits.device).view(1, 1, 3, 3)
    band = (F.conv2d(gt, k, padding=1).pow(2) + F.conv2d(gt, k.transpose(-2, -1), padding=1).pow(2)).sqrt()
    bw = band.squeeze(1).clamp(0, 1) * w
    return ((pred - gt.squeeze(1)).pow(2) * bw).sum() / bw.sum().clamp(min=1.0)


def supcon_loss(z, y, temperature=0.1):
    z = F.normalize(z.float(), dim=-1)
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    sim = (z @ z.t()) / temperature
    sim = sim - sim.max(1, keepdim=True).values.detach()
    log_prob = sim - torch.log((torch.exp(sim) * (~eye)).sum(1, keepdim=True) + 1e-12)
    pos = (y[:, None] == y[None, :]) & ~eye
    npos = pos.sum(1)
    ok = npos > 0
    if not ok.any():
        return z.sum() * 0.0
    return (-(log_prob * pos).sum(1)[ok] / npos[ok]).mean()


def raa_boundary_loss(affinities, seg):
    total, n = seg.new_tensor(0.0, dtype=torch.float32), 0
    for alpha in affinities:
        alpha = alpha.float()
        B, k2, h, w = alpha.shape
        k = int(round(k2 ** 0.5))
        pad = k // 2
        lb = (F.interpolate(seg.unsqueeze(1).float(), size=(h, w), mode="nearest").squeeze(1) == LESION).float()
        nb = F.unfold(F.pad(lb.unsqueeze(1), (pad,) * 4, mode="replicate"), kernel_size=k).view(B, k2, h, w)
        cross = (nb != lb.unsqueeze(1)).float()
        if cross.sum() > 0:
            total = total + (alpha * cross).sum() / cross.sum()
            n += 1
    return total / max(n, 1)


def consistency_loss(cls_logits, lesion_frac):
    healthy = F.softmax(cls_logits.float(), -1)[:, HEALTHY]
    return (healthy * lesion_frac.float()).mean()


def compute_losses(out, batch, cfg, progress):
    seg, y = batch["seg"].long(), batch["label"].long()
    w = _weights(seg, batch["valid"])
    decay = max(0.0, 1.0 - float(progress))
    parts = {
        "ce": F.cross_entropy(out["seg"].float(), seg, ignore_index=IGNORE),
        "tversky": tversky_loss(out["seg"], seg, w, cfg.tversky_alpha, cfg.tversky_beta),
        "boundary": boundary_loss(out["seg"], seg, w),
        "cls": F.cross_entropy(out["cls"].float(), y, label_smoothing=cfg.label_smoothing),
        "con": supcon_loss(out["proj"], y, cfg.supcon_temperature),
        "raa": raa_boundary_loss(out["affinity"], seg),
        "aux_seg": F.cross_entropy(out["seg_aux"].float(), seg, ignore_index=IGNORE),
        "aux_head": F.cross_entropy(out["cls_aux"].float(), y, label_smoothing=cfg.label_smoothing),
        "consistency": consistency_loss(out["cls"], out["lesion_frac"]),
    }
    l_seg = parts["ce"] + parts["tversky"] + cfg.lam_boundary * parts["boundary"]
    l_aux = (decay * cfg.lam_aux_seg * parts["aux_seg"] + decay * cfg.lam_aux_head * parts["aux_head"]
             + cfg.lam_consistency * parts["consistency"])
    total = l_seg + cfg.lam_cls * parts["cls"] + cfg.lam_con * parts["con"] + cfg.lam_raa * parts["raa"] + l_aux
    parts["aux_weight"] = decay
    return total, parts
