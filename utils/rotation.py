import torch
import torch.nn.functional as F
import numpy as np
import math
import csv
import os
from utils.metrics import generate_accuracy_reports

def rotate_tensor_2d(x, angle_rad):
    B, C, H, W = x.shape
    theta = torch.tensor([[ math.cos(angle_rad), -math.sin(angle_rad), 0],
                          [ math.sin(angle_rad),  math.cos(angle_rad), 0]],
                         device=x.device, dtype=x.dtype)
    grid = F.affine_grid(theta.unsqueeze(0).repeat(B,1,1), [B, C, H, W], align_corners=True)
    return F.grid_sample(x, grid, align_corners=True, padding_mode='zeros')


def rotation_consistency_loss(model, x, temperature=1.0):
    angle = (2*math.pi) * torch.rand(1, device=x.device).item()
    xr = rotate_tensor_2d(x, angle)
    y  = model(x)
    yr = model(xr)
    logp = F.log_softmax(y/temperature, dim=1)
    pr   = F.softmax(yr/temperature, dim=1)
    kl   = F.kl_div(logp, pr, reduction='batchmean')
    return kl


@torch.no_grad()
def eval_rotation_metrics(model, device, test_loader, angles_deg, temperature=1.0):
    """
    Inference-only rotation evaluation.
    Returns:
      results: list of dicts {angle_deg, OA, AA, Kappa, agree_with_0, kl_to_0}
    """
    model.eval()

    y_true_all = []
    base_pred_all = []
    base_prob_all = []

    for x, y in test_loader:
        x = x.to(device)
        y_true_all.append(y.numpy())

        logits0 = model(x)                            # (B, num_classes)
        prob0 = F.softmax(logits0 / temperature, 1)   # (B, num_classes)
        pred0 = prob0.argmax(dim=1)

        base_pred_all.append(pred0.cpu().numpy())
        base_prob_all.append(prob0.cpu())

    y_true_all = np.concatenate(y_true_all)
    base_pred_all = np.concatenate(base_pred_all)
    base_prob_all = torch.cat(base_prob_all, dim=0)  # (N, K)

    results = []

    for ang in angles_deg:
        angle_rad = math.radians(ang)

        rot_pred_all = []
        rot_prob_all = []

        for x, _ in test_loader:
            x = x.to(device)
            x_rot = rotate_tensor_2d(x, angle_rad)

            logitsr = model(x_rot)
            probr = F.softmax(logitsr / temperature, 1)
            predr = probr.argmax(dim=1)

            rot_pred_all.append(predr.cpu().numpy())
            rot_prob_all.append(probr.cpu())

        rot_pred_all = np.concatenate(rot_pred_all)
        rot_prob_all = torch.cat(rot_prob_all, dim=0)  # (N, K)

        _, oa, _, _, aa, kappa = generate_accuracy_reports(y_true_all, rot_pred_all)

        agree = float((rot_pred_all == base_pred_all).mean() * 100.0)

        eps = 1e-12
        p0 = base_prob_all.clamp_min(eps)
        pr = rot_prob_all.clamp_min(eps)
        kl = (p0 * (p0.log() - pr.log())).sum(dim=1).mean().item()

        results.append({
            "angle_deg": ang,
            "OA": float(oa),
            "AA": float(aa),
            "Kappa": float(kappa),
            "agree_with_0_pct": agree,
            "kl_to_0": float(kl),
        })

        print(f"[RotEval] {ang:3d}° | OA={oa:6.2f} | AA={aa:6.2f} | Kappa={kappa:6.2f} | "
              f"Agree0={agree:6.2f}% | KL0={kl:.4f}")

    return results


def save_rotation_eval_csv(rot_results, results_dir, filename="rotation_eval.csv"):
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    keys = ["angle_deg", "OA", "AA", "Kappa", "agree_with_0_pct", "kl_to_0"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rot_results)
    print(f"Saved rotation eval CSV: {path}")
