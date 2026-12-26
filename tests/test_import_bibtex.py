from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.import_bibtex import (  # noqa: E402
    KNOWN_TRACKS,
    clean_latex_text,
    derive_paper_id,
    enrich_metadata,
    main,
    parse_bibtex_file,
    scaffold_paper_yaml,
)


SAMPLE_BIB = r"""
@article{raonic2023cno,
  title = {{Convolutional Neural Operators} for Robust and Accurate Learning of {PDEs}},
  author = {Raoni{\'c}, Bogdan and Molinaro, Roberto and De Ryck, Tim and Rohner, Tobias and Bartolucci, Francesca and Alaifari, Rima and Mishra, Siddhartha and de B{\'e}zenac, Emmanuel},
  journal = {Advances in Neural Information Processing Systems},
  year = {2023},
  eprint = {2302.01178},
  archivePrefix = {arXiv},
  url = {https://github.com/camlab-ethz/ConvolutionalNeuralOperator}
}

@inproceedings{muller2024shift,
  title = {On the {Schr\"{o}dinger} Operator with {DeepONet}: Shifting Bases},
  author = {M{\"u}ller, Lukas and Garc{\'i}a, Jos\'e},
  booktitle = {International Conference on Learning Representations},
  year = {2024},
  doi = {10.1234/iclr.2024.0001}
}
""".strip()


def test_clean_latex_diacritics_and_braces() -> None:
    assert (
        clean_latex_text(r"Raoni{\'c}, Bogdan and {DeepONet}")
        == "Raonić, Bogdan and DeepONet"
    )
    assert clean_latex_text(r"Schr\"{o}dinger and M{\"u}ller") == "Schrödinger and Müller"
    assert clean_latex_text(r"Jos\'e de B{\'e}zenac") == "José de Bézenac"
    assert clean_latex_text(r"{\v{s}} and \c{c} and \~{n}") == "š and ç and ñ"
    assert clean_latex_text(r"{DeepM\&Mnet} --- {POD}--{DeepONet}") == "DeepM&Mnet — POD–DeepONet"
    assert clean_latex_text(r"  {FNO}:   Fourier\ Neural\ Operator  ") == "FNO: Fourier Neural Operator"
    assert clean_latex_text(r"Garc{\'{\i}}a, Gau{\ss}, and K\v{r}\'{i}\v{z}ek") == "García, Gauß, and Křížek"


def test_derive_paper_id_slug_format() -> None:
    entry_accent = {
        "author": r"Raoni{\'c}, Bogdan and Mishra, Siddhartha",
        "year": "2023",
        "title": r"{Convolutional Neural Operators} for Robust Learning",
    }
    slug_accent = derive_paper_id(entry_accent)
    assert slug_accent == "raonic2023convolutional"
    assert re.match(r"^[a-z0-9][a-z0-9_-]*$", slug_accent)

    entry_colon = {
        "author": "Lu, Lu and Jin, Pengzhan and Karniadakis, George Em",
        "year": "2021",
        "title": r"{DeepONet}: Learning nonlinear operators for identifying differential equations",
    }
    assert derive_paper_id(entry_colon) == "lu2021deeponet"

    entry_stopwords = {
        "author": r"M{\"u}ller, Lukas",
        "year": "2024",
        "title": r"On the {Schr\"{o}dinger} Operator",
    }
    assert derive_paper_id(entry_stopwords) == "muller2024schrodinger"


def test_parse_bibtex_file_preserves_raw_and_handles_missing_doi(tmp_path: Path) -> None:
    bib_path = tmp_path / "zotero.bib"
    bib_path.write_text(SAMPLE_BIB, encoding="utf-8")

    entries = parse_bibtex_file(bib_path)
    assert len(entries) == 2

    first, second = entries[0], entries[1]
    assert "@article{raonic2023cno," in first["raw_bibtex"]
    assert r"Raoni{\'c}" in first["raw_bibtex"]
    assert "@inproceedings{muller2024shift," in second["raw_bibtex"]

    # First entry has no DOI, second entry has raw DOI without URL prefix
    scaffold_no_doi = scaffold_paper_yaml(first, track="operator-baselines")
    assert scaffold_no_doi["links"]["doi"] is None
    assert scaffold_no_doi["links"]["arxiv"] == "https://arxiv.org/abs/2302.01178"
    assert (
        scaffold_no_doi["links"]["code"]
        == "https://github.com/camlab-ethz/ConvolutionalNeuralOperator"
    )
    assert scaffold_no_doi["authors"][0] == "Bogdan Raonić"

    scaffold_with_doi = scaffold_paper_yaml(second, track="basis-nwidth")
    assert scaffold_with_doi["links"]["doi"] == "https://doi.org/10.1234/iclr.2024.0001"
    assert scaffold_with_doi["links"]["arxiv"] is None
    assert scaffold_with_doi["authors"] == ["Lukas Müller", "José García"]


def test_parse_and_scaffold_skips_existing_unless_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bib_path = tmp_path / "export.bib"
    bib_path.write_text(SAMPLE_BIB, encoding="utf-8")
    out_dir = tmp_path / "papers"

    # First run: creates both YAML files and prints TODO checklist
    exit_code_1 = main(
        [str(bib_path), "--track", "basis-nwidth", "--out", str(out_dir)]
    )
    assert exit_code_1 == 0
    stdout_1 = capsys.readouterr().out
    assert "TODO" in stdout_1
    assert "edges.yaml" in stdout_1

    generated_files = sorted(out_dir.glob("*.yaml"))
    assert len(generated_files) == 2
    target_file = out_dir / "raonic2023convolutional.yaml"
    assert target_file.exists()

    # Mark file with a user edit sentinel
    sentinel = "\n# CUSTOM USER NOTE\n"
    target_file.write_text(
        target_file.read_text(encoding="utf-8") + sentinel, encoding="utf-8"
    )

    # Second run without --force: idempotently skips existing files
    exit_code_2 = main(
        [str(bib_path), "--track", "basis-nwidth", "--out", str(out_dir)]
    )
    assert exit_code_2 == 0
    stdout_2 = capsys.readouterr().out
    assert "skip" in stdout_2.lower()
    assert sentinel in target_file.read_text(encoding="utf-8")

    # Third run with --force: overwrites existing files
    exit_code_3 = main(
        [str(bib_path), "--track", "basis-nwidth", "--out", str(out_dir), "--force"]
    )
    assert exit_code_3 == 0
    assert sentinel not in target_file.read_text(encoding="utf-8")


def test_enrich_gracefully_handles_offline_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_entry = {
        "ID": "lu2021deeponet",
        "ENTRYTYPE": "article",
        "title": "Learning nonlinear operators via {DeepONet}",
        "author": "Lu, Lu and Jin, Pengzhan and Karniadakis, George Em",
        "year": "2021",
        "eprint": "1910.03193",
        "doi": "10.1038/s42256-021-00302-5",
    }
    snapshot = dict(original_entry)

    def fake_urlopen_urlerror(*args, **kwargs):
        raise urllib.error.URLError("Network is unreachable")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_urlerror)

    with pytest.warns(RuntimeWarning):
        enriched = enrich_metadata(original_entry, timeout=0.5)

    assert enriched == snapshot
    assert original_entry == snapshot

    def fake_urlopen_timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_timeout)

    with pytest.warns(RuntimeWarning):
        enriched_timeout = enrich_metadata(original_entry, timeout=0.5)

    assert enriched_timeout == snapshot


def test_enrich_merges_arxiv_and_openalex_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/1910.03193v3</id>
        <title>Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators</title>
        <summary>  We propose DeepONet to learn nonlinear operators accurately.  </summary>
        <published>2019-10-07T00:00:00Z</published>
        <arxiv:doi>10.1038/s42256-021-00302-5</arxiv:doi>
      </entry>
    </feed>
    """

    openalex_json = json.dumps(
        {
            "title": "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators",
            "doi": "https://doi.org/10.1038/s42256-021-00302-5",
            "publication_year": 2021,
            "primary_location": {
                "source": {"display_name": "Nature Machine Intelligence"}
            },
            "abstract_inverted_index": {
                "DeepONet": [0],
                "learns": [1],
                "operators.": [2],
            },
        }
    ).encode("utf-8")

    class _FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

    def fake_urlopen(req, timeout=5.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "export.arxiv.org" in url:
            return _FakeResponse(arxiv_xml)
        if "api.openalex.org" in url:
            return _FakeResponse(openalex_json)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    entry = {
        "ID": "lu2021deeponet",
        "ENTRYTYPE": "article",
        "title": "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators",
        "author": "Lu, Lu and Jin, Pengzhan and Karniadakis, George Em",
        "year": "2021",
        "eprint": "1910.03193",
    }

    enriched = enrich_metadata(entry, timeout=2.0)
    assert enriched["arxiv_url"] == "https://arxiv.org/abs/1910.03193"
    assert enriched["doi"] == "https://doi.org/10.1038/s42256-021-00302-5"
    assert enriched["journal"] == "Nature Machine Intelligence"
    assert "DeepONet" in enriched["abstract"]


def test_scaffold_paper_yaml_matches_paper_schema_and_validates(
    tmp_path: Path,
) -> None:
    expected_top_level_keys = {
        "id",
        "shortName",
        "title",
        "authors",
        "year",
        "venue",
        "track",
        "tags",
        "links",
        "bibtex",
        "summary",
        "problemBackground",
        "mathFormulation",
        "architectureDiff",
        "theoryGuarantees",
        "benchmarks",
        "limitations",
        "extensions",
        "matrixAttributes",
        "pdeDemoIds",
    }

    bib_path = tmp_path / "sample.bib"
    bib_path.write_text(SAMPLE_BIB, encoding="utf-8")
    entries = parse_bibtex_file(bib_path)

    for entry, track in [
        (entries[0], "operator-baselines"),
        (entries[1], "basis-nwidth"),
    ]:
        paper = scaffold_paper_yaml(entry, track=track)
        assert set(paper.keys()) == expected_top_level_keys

        # Validate both unedited raw scaffold AND edited YAML against real TypeScript PaperSchema + KaTeX
        raw_yaml_file = tmp_path / f"{paper['id']}_raw.yaml"
        raw_yaml_file.write_text(
            yaml.safe_dump(paper, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        # Fill realistic values for TODO placeholders and verify against real TypeScript PaperSchema
        paper["summary"] = "此論文提出新穎的神經算子方法以提升偏微分方程近似精度。"
        paper["problemBackground"] = "傳統神經算子面臨高頻誤差與網格相依性挑戰。"
        paper["mathFormulation"] = {
            "equation": r"G_\theta(u)(y) = \sum_{k=1}^{p} b_k(u) t_k(y)",
            "explanation": "透過分支與主幹網路內積近似非線性算子。",
        }
        paper["theoryGuarantees"] = "在連續緊緻集上具備通用算子逼近保證。"
        paper["limitations"] = ["需要大量配對數值模擬資料。"]
        paper["extensions"] = ["可結合多保真訓練與物理殘差損失。"]
        paper["matrixAttributes"]["inputRepresentation"] = "均勻感測器離散向量"
        paper["matrixAttributes"]["complexity"] = "O(N * p)"
        paper["matrixAttributes"]["primaryPdes"] = ["1D Advection", "2D Darcy Flow"]

        yaml_file = tmp_path / f"{paper['id']}.yaml"
        yaml_file.write_text(
            yaml.safe_dump(paper, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        # Validate directly against src/types/corpus.ts PaperSchema & KaTeX via tsx
        check_script = (
            "import fs from 'node:fs';"
            "import yaml from 'js-yaml';"
            "import katex from 'katex';"
            "import { PaperSchema } from './src/types/corpus.ts';"
            f"for (const filePath of [{json.dumps(str(raw_yaml_file))}, {json.dumps(str(yaml_file))}]) {{"
            "  const raw = fs.readFileSync(filePath, 'utf8');"
            "  const parsed = PaperSchema.parse(yaml.load(raw));"
            "  for (const expr of [parsed.mathFormulation.equation, parsed.architectureDiff.vanillaFormula, parsed.architectureDiff.variantFormula]) {"
            "    katex.renderToString(expr, { throwOnError: true, displayMode: true, strict: 'error' });"
            "  }"
            "}"
            "console.log('VALID');"
        )
        proc = subprocess.run(
            ["npx", "tsx", "-e", check_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"PaperSchema/KaTeX validation failed: {proc.stderr}"
        assert "VALID" in proc.stdout


def test_cli_enrich_offline_degrades_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bib_path = tmp_path / "offline.bib"
    bib_path.write_text(SAMPLE_BIB, encoding="utf-8")
    out_dir = tmp_path / "out"

    def fake_urlopen(*args, **kwargs):
        raise urllib.error.URLError("offline environment")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    with pytest.warns(RuntimeWarning):
        exit_code = main(
            [
                str(bib_path),
                "--track",
                "physics-weak",
                "--out",
                str(out_dir),
                "--enrich",
                "--timeout",
                "0.2",
            ]
        )

    assert exit_code == 0
    assert len(list(out_dir.glob("*.yaml"))) == 2


def test_interface_problems_track_scaffold(tmp_path: Path) -> None:
    assert "interface-problems" in KNOWN_TRACKS

    bib_path = tmp_path / "interface.bib"
    bib_path.write_text(SAMPLE_BIB, encoding="utf-8")
    entries = parse_bibtex_file(bib_path)

    paper = scaffold_paper_yaml(entries[1], track="interface-problems")
    assert paper["track"] == "interface-problems"
    assert paper["architectureDiff"]["modifiedBlocks"] == ["geometry"]
    assert "geometry" in paper["architectureDiff"]["blockAnnotations"]

    out_dir = tmp_path / "out_interface"
    exit_code = main(
        [str(bib_path), "--track", "interface-problems", "--out", str(out_dir)]
    )
    assert exit_code == 0
    assert len(list(out_dir.glob("*.yaml"))) == 2


