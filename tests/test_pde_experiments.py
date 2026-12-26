"""Validation and scientific sanity tests for the 5 CPU PDE benchmark datasets."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PDE_DIR = REPO_ROOT / "public" / "data" / "pde"
PAPERS_DIR = REPO_ROOT / "data" / "papers"
EXPECTED_IDS = [
    "antiderivative_1d",
    "advection_1d",
    "burgers_1d",
    "darcy_2d",
    "elliptic_interface_2d",
]


def _load_json(filename: str) -> dict[str, Any]:
    path = PDE_DIR / filename
    assert path.exists(), f"Missing PDE JSON file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value {obj} at {path}"
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")


def _model_map(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["id"]: m for m in dataset["models"]}


def test_all_pde_jsons_exist_and_are_finite() -> None:
    """Loads manifest.json + all 5 JSONs; asserts zero NaN/Inf, paper ID integrity,
    and exact grid shape alignment.
    """
    manifest = _load_json("manifest.json")
    _assert_all_finite(manifest, "manifest")

    problems = manifest["problems"]
    assert [p["id"] for p in problems] == EXPECTED_IDS

    valid_paper_ids = {p.stem for p in PAPERS_DIR.glob("*.yaml")}

    for entry in problems:
        ds = _load_json(entry["file"])
        _assert_all_finite(ds, entry["id"])
        assert ds["id"] == entry["id"]
        assert ds["dimension"] == entry["dimension"]
        for field in ("title", "titleZh", "equation", "description", "relatedPaperIds"):
            assert ds[field] == entry[field], f"Manifest mismatch on {entry['id']}.{field}"
        assert len(ds["models"]) == entry["modelCount"]
        assert len(ds["samples"]) == entry["sampleCount"]

        # Verify paper references exist in data/papers/*.yaml
        for pid in ds["relatedPaperIds"]:
            assert pid in valid_paper_ids, f"Unknown relatedPaperId '{pid}' in {ds['id']}"
        for model in ds["models"]:
            if model.get("paperId"):
                assert (
                    model["paperId"] in valid_paper_ids
                ), f"Unknown model paperId '{model['paperId']}' in {ds['id']}"
            assert model["meanRelL2"] >= 0.0
            assert model["params"] > 0

        model_ids = {m["id"] for m in ds["models"]}
        nx = len(ds["grid"]["x"])
        dim = ds["dimension"]

        if dim == "1d":
            assert nx == 64
            assert len(ds["samples"]) == 5
            for sample in ds["samples"]:
                assert len(sample["input"]) == nx
                assert len(sample["groundTruth"]) == nx
                gt = np.asarray(sample["groundTruth"], dtype=np.float64)
                assert set(sample["predictions"].keys()) == model_ids
                for mid, pred_obj in sample["predictions"].items():
                    pred = np.asarray(pred_obj["pred"], dtype=np.float64)
                    abs_err = np.asarray(pred_obj["absError"], dtype=np.float64)
                    assert pred.shape == (nx,)
                    assert abs_err.shape == (nx,)
                    assert np.max(np.abs(abs_err - np.abs(pred - gt))) < 1e-3
                    assert pred_obj["relL2"] >= 0.0

        elif dim == "1d_spacetime":
            nt = len(ds["grid"]["t"])
            assert (nx, nt) == (64, 33)
            assert len(ds["samples"]) == 4
            for sample in ds["samples"]:
                assert len(sample["input"]) == nx
                gt = np.asarray(sample["groundTruth"], dtype=np.float64)
                assert gt.shape == (nt, nx)
                assert set(sample["predictions"].keys()) == model_ids
                for mid, pred_obj in sample["predictions"].items():
                    pred = np.asarray(pred_obj["pred"], dtype=np.float64)
                    abs_err = np.asarray(pred_obj["absError"], dtype=np.float64)
                    assert pred.shape == (nt, nx)
                    assert abs_err.shape == (nt, nx)
                    assert np.max(np.abs(abs_err - np.abs(pred - gt))) < 1e-3
                    assert pred_obj["relL2"] >= 0.0

        elif dim == "2d":
            ny = len(ds["grid"]["y"])
            assert (ny, nx) == (32, 32)
            assert len(ds["samples"]) == 4
            for sample in ds["samples"]:
                assert np.asarray(sample["input"]).shape == (ny, nx)
                gt = np.asarray(sample["groundTruth"], dtype=np.float64)
                assert gt.shape == (ny, nx)
                if "interfaceLevelSet" in sample:
                    phi = np.asarray(sample["interfaceLevelSet"], dtype=np.float64)
                    assert phi.shape == (ny, nx)
                    assert float(np.min(phi)) < 0.0 < float(np.max(phi)), (
                        f"interfaceLevelSet in {ds['id']} {sample['id']} must cross 0"
                    )
                assert set(sample["predictions"].keys()) == model_ids
                for mid, pred_obj in sample["predictions"].items():
                    pred = np.asarray(pred_obj["pred"], dtype=np.float64)
                    abs_err = np.asarray(pred_obj["absError"], dtype=np.float64)
                    assert pred.shape == (ny, nx)
                    assert abs_err.shape == (ny, nx)
                    assert np.max(np.abs(abs_err - np.abs(pred - gt))) < 1e-3
                    assert pred_obj["relL2"] >= 0.0
        else:
            pytest.fail(f"Unexpected dimension: {dim}")


def test_scientific_contrasts_hold() -> None:
    """Verifies genuine scientific contrasts across all 5 PDE benchmarks."""
    # 1. Antiderivative: POD & Two-Step QR meanRelL2 < Vanilla
    anti = _load_json("antiderivative_1d.json")
    anti_m = _model_map(anti)
    assert anti_m["pod_deeponet"]["meanRelL2"] < anti_m["vanilla_deeponet"]["meanRelL2"]
    assert anti_m["two_step_qr_deeponet"]["meanRelL2"] < anti_m["vanilla_deeponet"]["meanRelL2"]

    # 2. Advection: Shift-DeepONet meanRelL2 < Vanilla (clearly overcomes linear n-width barrier)
    adv = _load_json("advection_1d.json")
    adv_m = _model_map(adv)
    assert adv_m["shift_deeponet"]["meanRelL2"] < adv_m["vanilla_deeponet"]["meanRelL2"]

    # 3. Burgers: PI-DeepONet & 1D FNO meanRelL2 < low-data Vanilla
    burg = _load_json("burgers_1d.json")
    burg_m = _model_map(burg)
    assert burg_m["pi_deeponet"]["meanRelL2"] < burg_m["vanilla_deeponet"]["meanRelL2"]
    assert burg_m["fno_1d"]["meanRelL2"] < burg_m["vanilla_deeponet"]["meanRelL2"]

    # 4. Darcy 2D: POD-DeepONet & 2D FNO meanRelL2 < Vanilla, and 8 2D basis modes exported
    darcy = _load_json("darcy_2d.json")
    darcy_m = _model_map(darcy)
    assert darcy_m["pod_deeponet"]["meanRelL2"] < darcy_m["vanilla_deeponet"]["meanRelL2"]
    assert darcy_m["fno_2d"]["meanRelL2"] < darcy_m["vanilla_deeponet"]["meanRelL2"]

    shared = darcy["sharedBasisModes"]
    assert "pod_deeponet" in shared
    assert "vanilla_deeponet" in shared
    pod_modes = np.asarray(shared["pod_deeponet"]["modes"], dtype=np.float64)
    van_modes = np.asarray(shared["vanilla_deeponet"]["modes"], dtype=np.float64)
    assert pod_modes.shape == (8, 32, 32)
    assert van_modes.shape == (8, 32, 32)
    assert np.all(np.std(pod_modes, axis=(1, 2)) > 1e-4)
    assert np.all(np.std(van_modes, axis=(1, 2)) > 1e-4)
    for sample in darcy["samples"]:
        decomp = sample["basisDecomposition"]
        assert "vanilla_deeponet" in decomp
        assert "pod_deeponet" in decomp
        for mid in ("vanilla_deeponet", "pod_deeponet"):
            assert len(decomp[mid]["branchCoeffs"]) == 24
            assert len(decomp[mid]["relL2ByRank"]) == 24
            assert abs(decomp[mid]["relL2ByRank"][-1] - sample["predictions"][mid]["relL2"]) < 1e-3

    # 5. Elliptic Interface 2D: XI-DeepONet & ELM-IONet outperform Vanilla;
    #    XI-DeepONet also outperforms fixed-interface IONet on variable radii
    eint = _load_json("elliptic_interface_2d.json")
    eint_m = _model_map(eint)
    assert eint_m["xi_deeponet"]["meanRelL2"] < eint_m["vanilla_deeponet"]["meanRelL2"]
    assert eint_m["xi_deeponet"]["meanRelL2"] < eint_m["ionet_fixed"]["meanRelL2"]
    assert eint_m["elm_ionet"]["meanRelL2"] < eint_m["vanilla_deeponet"]["meanRelL2"]
    assert "sharedBasisModes" not in eint
    for sample in eint["samples"]:
        assert "interfaceLevelSet" in sample
        assert "basisDecomposition" not in sample


def test_rank_p_basis_reconstruction_matches_prediction() -> None:
    """Checks b0 + sum_{k=1}^P b_k * tau_k matches pred within 1e-3 for Antiderivative & Advection."""
    for filename, expected_models in [
        ("antiderivative_1d.json", ["vanilla_deeponet", "pod_deeponet", "two_step_qr_deeponet"]),
        ("advection_1d.json", ["vanilla_deeponet", "shift_deeponet"]),
    ]:
        ds = _load_json(filename)
        for sample in ds["samples"]:
            gt = np.asarray(sample["groundTruth"], dtype=np.float64)
            decomp_map = sample["basisDecomposition"]
            assert set(expected_models).issubset(set(decomp_map.keys()))

            for mid in expected_models:
                decomp = decomp_map[mid]
                b0 = float(decomp["bias"])
                coeffs = np.asarray(decomp["branchCoeffs"], dtype=np.float64)
                modes = np.asarray(decomp["trunkModes"], dtype=np.float64)
                rel_by_rank = np.asarray(decomp["relL2ByRank"], dtype=np.float64)
                pred = np.asarray(sample["predictions"][mid]["pred"], dtype=np.float64)

                assert coeffs.shape == (16,)
                assert modes.shape == (16, 64)
                assert rel_by_rank.shape == (16,)

                reconstructed = b0 + coeffs @ modes
                max_diff = float(np.max(np.abs(reconstructed - pred)))
                assert max_diff < 1e-3, (
                    f"{filename} {sample['id']} {mid}: reconstruction max diff {max_diff:.6f} >= 1e-3"
                )

                # Final rank-P relL2 should match stored prediction relL2 within rounding tolerance
                recon_rel_l2 = float(
                    np.linalg.norm(reconstructed - gt) / (np.linalg.norm(gt) + 1e-12)
                )
                assert abs(rel_by_rank[-1] - recon_rel_l2) < 1e-3
                assert abs(rel_by_rank[-1] - sample["predictions"][mid]["relL2"]) < 1e-3


def test_pde_jsons_validate_against_ts_zod_schemas_and_katex() -> None:
    """Cross-validates all 5 PDE JSONs against src/types/pde.ts Zod schemas and KaTeX."""
    check_script = (
        "import fs from 'node:fs';"
        "import path from 'node:path';"
        "import katex from 'katex';"
        "import { PdeManifestSchema, PdeDatasetSchema } from './src/types/pde.ts';"
        "const pdeDir = path.resolve('public/data/pde');"
        "const manifestRaw = JSON.parse(fs.readFileSync(path.join(pdeDir, 'manifest.json'), 'utf8'));"
        "const manifest = PdeManifestSchema.parse(manifestRaw);"
        "for (const entry of manifest.problems) {"
        "  katex.renderToString(entry.equation, { throwOnError: true, displayMode: true, strict: 'error' });"
        "  const dsRaw = JSON.parse(fs.readFileSync(path.join(pdeDir, entry.file), 'utf8'));"
        "  const ds = PdeDatasetSchema.parse(dsRaw);"
        "  katex.renderToString(ds.equation, { throwOnError: true, displayMode: true, strict: 'error' });"
        "}"
        "console.log('ZOD_AND_KATEX_OK:' + manifest.problems.length);"
    )
    proc = subprocess.run(
        ["npx", "tsx", "-e", check_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"TypeScript Zod/KaTeX validation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "ZOD_AND_KATEX_OK:5" in proc.stdout
