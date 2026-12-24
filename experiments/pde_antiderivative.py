"""Benchmark 1: 1D Antiderivative Operator (s'(x) = u(x), s(0) = 0).

Compares Vanilla DeepONet vs POD-DeepONet vs Two-Step QR-DeepONet (P = 16)
on Gaussian Random Field inputs integrated via high-order Simpson quadrature.
Exports 5 diverse test samples with full rank-p basis decomposition.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import cumulative_simpson

from experiments.common import (
    MODEL_COLORS,
    OUTPUT_DIR,
    PODDeepONet,
    TwoStepQRDeepONet,
    VanillaDeepONet,
    compute_basis_decomposition,
    count_parameters,
    order_modes_by_energy,
    rel_l2,
    round_nested,
    round_sig,
    set_seed,
    write_json,
)


def sample_grf_antiderivative(
    n_samples: int,
    n_grid: int = 64,
    length_scale: float = 0.2,
    refine: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate GRF inputs u(x) and exact Simpson-integrated antiderivatives s(x)."""
    if rng is None:
        rng = np.random.default_rng(42)
    n_fine = (n_grid - 1) * refine + 1
    x_fine = np.linspace(0.0, 1.0, n_fine, dtype=np.float64)
    x = x_fine[::refine]

    diff = x_fine[:, None] - x_fine[None, :]
    cov = np.exp(-0.5 * (diff / length_scale) ** 2) + 1e-10 * np.eye(n_fine)
    chol = np.linalg.cholesky(cov)

    z = rng.standard_normal((n_samples, n_fine))
    u_fine = z @ chol.T
    s_fine = cumulative_simpson(u_fine, x=x_fine, initial=0.0, axis=-1)

    u = u_fine[:, ::refine]
    s = s_fine[:, ::refine]
    return x, u, s


def _train_vanilla(
    u_train: torch.Tensor,
    s_train: torch.Tensor,
    y_grid: torch.Tensor,
    rank: int = 16,
    epochs: int = 800,
    lr: float = 4e-3,
    batch_size: int = 160,
) -> VanillaDeepONet:
    model = VanillaDeepONet(
        branch_in=u_train.shape[1],
        trunk_in=1,
        p=rank,
        branch_hidden=(64, 64),
        trunk_hidden=(64, 64),
        activation="tanh",
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = u_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(u_train[idx], y_grid)
            loss = F.mse_loss(pred, s_train[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_pod(
    u_train: torch.Tensor,
    s_train: torch.Tensor,
    rank: int = 16,
    epochs: int = 1000,
    lr: float = 4e-3,
    batch_size: int = 160,
) -> PODDeepONet:
    s_np = s_train.numpy().astype(np.float64)
    mean_bias = float(s_np.mean())
    s_centered = s_np - mean_bias
    _, _, vt = np.linalg.svd(s_centered, full_matrices=False)
    pod_modes = vt[:rank, :].astype(np.float32)  # (P, nx), orthonormal rows

    c_target = torch.as_tensor(s_centered @ pod_modes.T, dtype=torch.float32)  # (N, P)

    model = PODDeepONet(
        branch_in=u_train.shape[1],
        pod_modes=pod_modes,
        mean_bias=mean_bias,
        branch_hidden=(64, 64),
        activation="tanh",
    )
    opt = torch.optim.Adam(model.branch.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    n = u_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred_c = model.branch(u_train[idx])
            loss = F.mse_loss(pred_c, c_target[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_two_step_qr(
    u_train: torch.Tensor,
    s_train: torch.Tensor,
    y_grid: torch.Tensor,
    rank: int = 16,
) -> TwoStepQRDeepONet:
    model = TwoStepQRDeepONet(
        branch_in=u_train.shape[1],
        trunk_in=1,
        p=rank,
        branch_hidden=(64, 64),
        trunk_hidden=(64, 64),
        activation="tanh",
    )
    c_star = model.fit_step1_trunk(y_grid, s_train, epochs=750, lr=5e-3)
    model.fit_step2_branch(u_train, c_star, epochs=1000, lr=4e-3, batch_size=160)
    model.eval()
    return model


def run_antiderivative_benchmark(
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 1D Antiderivative benchmark and write antiderivative_1d.json."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    n_grid = 64
    rank = 16
    n_train = 320
    n_test = 80

    x, u_all, s_all = sample_grf_antiderivative(
        n_samples=n_train + n_test,
        n_grid=n_grid,
        length_scale=0.2,
        refine=4,
        rng=rng,
    )
    u_train_np, s_train_np = u_all[:n_train], s_all[:n_train]
    u_test_np, s_test_np = u_all[n_train:], s_all[n_train:]

    u_train = torch.as_tensor(u_train_np, dtype=torch.float32)
    s_train = torch.as_tensor(s_train_np, dtype=torch.float32)
    u_test = torch.as_tensor(u_test_np, dtype=torch.float32)
    y_grid = torch.as_tensor(x[:, None], dtype=torch.float32)

    vanilla = _train_vanilla(u_train, s_train, y_grid, rank=rank)
    pod = _train_pod(u_train, s_train, rank=rank)
    two_step = _train_two_step_qr(u_train, s_train, y_grid, rank=rank)

    # Evaluate on full test set
    with torch.no_grad():
        van_b, van_tau, van_bias = vanilla.decompose(u_test, y_grid)
        van_b, van_tau, _ = order_modes_by_energy(van_b, van_tau)
        van_pred = van_b @ van_tau + van_bias

        pod_b, pod_tau, pod_bias = pod.decompose(u_test)
        pod_pred = pod_b @ pod_tau + pod_bias

        qr_b, qr_tau, qr_bias = two_step.decompose(u_test)
        qr_pred = qr_b @ qr_tau + qr_bias

    van_errs = [rel_l2(van_pred[i], s_test_np[i]) for i in range(n_test)]
    pod_errs = [rel_l2(pod_pred[i], s_test_np[i]) for i in range(n_test)]
    qr_errs = [rel_l2(qr_pred[i], s_test_np[i]) for i in range(n_test)]

    # Pick 5 diverse representative test samples spanning smoothness/amplitude quantiles
    norms = np.linalg.norm(s_test_np, axis=1)
    order_idx = np.argsort(norms)
    selected_indices = [int(order_idx[int(q * (n_test - 1))]) for q in (0.12, 0.30, 0.50, 0.72, 0.88)]
    sample_labels = [
        "Sample 1 · Low-Amplitude GRF",
        "Sample 2 · Smooth Unimodal GRF",
        "Sample 3 · Balanced Multi-Mode GRF",
        "Sample 4 · Oscillatory High-Energy GRF",
        "Sample 5 · Steep Gradient GRF",
    ]

    model_outputs = {
        "vanilla_deeponet": (van_pred, van_b, van_tau, van_bias),
        "pod_deeponet": (pod_pred, pod_b, pod_tau, pod_bias),
        "two_step_qr_deeponet": (qr_pred, qr_b, qr_tau, qr_bias),
    }

    samples_json: list[dict[str, Any]] = []
    for k_idx, test_idx in enumerate(selected_indices):
        gt = s_test_np[test_idx]
        predictions: dict[str, Any] = {}
        basis_decomp: dict[str, Any] = {}
        for mid, (preds, b_all, tau_all, bias_val) in model_outputs.items():
            p_arr = preds[test_idx]
            abs_err = np.abs(p_arr - gt)
            predictions[mid] = {
                "pred": round_nested(p_arr),
                "absError": round_nested(abs_err),
                "relL2": round_sig(rel_l2(p_arr, gt)),
            }
            basis_decomp[mid] = compute_basis_decomposition(
                branch_coeffs=b_all[test_idx],
                trunk_modes=tau_all,
                bias=bias_val,
                ground_truth=gt,
                include_trunk_modes=True,
            )

        samples_json.append(
            {
                "id": f"sample_{k_idx + 1}",
                "label": sample_labels[k_idx],
                "inputLabel": "GRF Input u(x)",
                "outputLabel": "Antiderivative s(x)",
                "input": round_nested(u_test_np[test_idx]),
                "groundTruth": round_nested(gt),
                "predictions": predictions,
                "basisDecomposition": basis_decomp,
            }
        )

    models_meta = [
        {
            "id": "vanilla_deeponet",
            "name": "Vanilla DeepONet",
            "paperId": "lu2021deeponet",
            "meanRelL2": round_sig(float(np.mean(van_errs))),
            "params": count_parameters(vanilla),
            "color": MODEL_COLORS["vanilla_deeponet"],
        },
        {
            "id": "pod_deeponet",
            "name": "POD-DeepONet",
            "paperId": "lu2022comprehensive",
            "meanRelL2": round_sig(float(np.mean(pod_errs))),
            "params": count_parameters(pod),
            "color": MODEL_COLORS["pod_deeponet"],
        },
        {
            "id": "two_step_qr_deeponet",
            "name": "Two-Step QR-DeepONet",
            "paperId": "lee2024twostep",
            "meanRelL2": round_sig(float(np.mean(qr_errs))),
            "params": count_parameters(two_step),
            "color": MODEL_COLORS["two_step_qr_deeponet"],
        },
    ]

    dataset: dict[str, Any] = {
        "id": "antiderivative_1d",
        "dimension": "1d",
        "title": "1D Antiderivative Operator",
        "titleZh": "一維反導數算子（Antiderivative）",
        "equation": r"\frac{ds}{dx} = u(x),\quad s(0) = 0,\quad x \in [0, 1]",
        "description": (
            "Maps Gaussian random field forcing functions u(x) to their cumulative integral s(x) "
            "on 64 grid points. Compares joint MLP Trunk training (Vanilla DeepONet) against "
            "orthonormal basis constructions (POD-DeepONet and Two-Step QR-DeepONet) at rank P = 16."
        ),
        "relatedPaperIds": [
            "lu2021deeponet",
            "lu2022comprehensive",
            "lee2024twostep",
            "seidman2022nomad",
            "kissas2022loca",
        ],
        "grid": {
            "x": round_nested(x),
            "xLabel": "Spatial coordinate x",
        },
        "models": models_meta,
        "samples": samples_json,
        "sharedBasisModes": {
            "vanilla_deeponet": {
                "label": "Learned MLP Trunk Modes (Vanilla DeepONet, P=16)",
                "modes": round_nested(van_tau),
            },
            "pod_deeponet": {
                "label": "Exact SVD / POD Basis Modes (POD-DeepONet, P=16)",
                "modes": round_nested(pod_tau),
            },
            "two_step_qr_deeponet": {
                "label": "QR-Orthogonalized Neural Trunk Modes (Two-Step DeepONet, P=16)",
                "modes": round_nested(qr_tau),
            },
        },
    }

    out_path = output_dir / "antiderivative_1d.json"
    size_bytes = write_json(out_path, dataset)
    elapsed = time.perf_counter() - t0
    print(
        f"[antiderivative_1d] done in {elapsed:.1f}s ({size_bytes / 1024:.1f} KB) | "
        f"Vanilla={models_meta[0]['meanRelL2']:.4f}, "
        f"POD={models_meta[1]['meanRelL2']:.4f}, "
        f"QR={models_meta[2]['meanRelL2']:.4f}"
    )
    return {
        "manifest_entry": {
            "id": dataset["id"],
            "file": "antiderivative_1d.json",
            "dimension": dataset["dimension"],
            "title": dataset["title"],
            "titleZh": dataset["titleZh"],
            "equation": dataset["equation"],
            "description": dataset["description"],
            "relatedPaperIds": dataset["relatedPaperIds"],
            "modelCount": len(models_meta),
            "sampleCount": len(samples_json),
        },
        "elapsed": elapsed,
        "size_bytes": size_bytes,
        "models": models_meta,
    }


if __name__ == "__main__":
    run_antiderivative_benchmark()
