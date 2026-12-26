#!/usr/bin/env python3
"""Zotero BibTeX importer CLI for Neural Operator Zoo.

Parses Zotero-exported `.bib` files, strips LaTeX diacritics/braces, derives
canonical `<firstauthor><year><keyword>` paper IDs, optionally enriches metadata
via arXiv Atom & OpenAlex Works APIs (with graceful offline fallback), and
scaffolds schema-compliant `data/papers/<id>.yaml` skeletons.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import bibtexparser
from bibtexparser.bibdatabase import BibDatabase
from bibtexparser.bparser import BibTexParser
import yaml

USER_AGENT = (
    "neural-operator-zoo-importer/1.0 "
    "(https://github.com/albertwang1104/neural-operator-zoo)"
)

KNOWN_TRACKS = (
    "foundation-theory",
    "physics-weak",
    "basis-nwidth",
    "multi-uq",
    "geometry-hybrid",
    "operator-baselines",
    "interface-problems",
)

# Combining Unicode diacritical marks for LaTeX accent commands.
_PUNCT_ACCENTS: dict[str, str] = {
    "'": "\u0301",  # acute
    "`": "\u0300",  # grave
    "^": "\u0302",  # circumflex
    '"': "\u0308",  # diaeresis / umlaut
    "~": "\u0303",  # tilde
    "=": "\u0304",  # macron
    ".": "\u0307",  # dot above
}

_LETTER_ACCENTS: dict[str, str] = {
    "u": "\u0306",  # breve
    "v": "\u030c",  # caron
    "H": "\u030b",  # double acute
    "c": "\u0327",  # cedilla
    "k": "\u0328",  # ogonek
    "r": "\u030a",  # ring above
    "d": "\u0323",  # dot below
    "b": "\u0331",  # line below
}

_SPECIAL_LATEX_LETTERS: dict[str, str] = {
    "aa": "å",
    "AA": "Å",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "o": "ø",
    "O": "Ø",
    "l": "ł",
    "L": "Ł",
    "ss": "ß",
    "i": "i",
    "j": "j",
}

_ASCII_TRANSLITERATIONS: dict[str, str] = {
    "ł": "l",
    "Ł": "L",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ß": "ss",
    "đ": "d",
    "Đ": "D",
}

_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "on",
        "of",
        "for",
        "in",
        "to",
        "with",
        "and",
        "or",
        "by",
        "via",
        "from",
        "at",
        "as",
        "is",
        "are",
        "be",
        "this",
        "that",
        "into",
        "over",
        "under",
        "through",
        "towards",
        "toward",
        "using",
        "based",
    }
)

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:\s*)?"
    r"((?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?/\d{7})(?:v\d+)?)",
    re.IGNORECASE,
)

_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")


class _LiteralDumper(yaml.SafeDumper):
    """YAML dumper that uses block literal style (`|`) for multiline strings."""


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_LiteralDumper.add_representer(str, _represent_str)


def clean_latex_text(text: str) -> str:
    """Strip LaTeX diacritic macros, escaped punctuation, and grouping braces.

    Examples:
        >>> clean_latex_text(r"Raoni{\\'c}, Bogdan and {DeepONet}")
        'Raonić, Bogdan and DeepONet'
    """
    if not text:
        return ""

    s = text

    # Preserve literal escaped braces before stripping grouping braces.
    left_brace_token = "\x00LBRACE\x00"
    right_brace_token = "\x00RBRACE\x00"
    s = s.replace(r"\{", left_brace_token).replace(r"\}", right_brace_token)

    # Punctuation accents: \'{c}, \'c, \"{o}, {\"u}, \'\i, \'{\i}, etc.
    def _replace_punct_accent(match: re.Match[str]) -> str:
        cmd = match.group(1)
        char = match.group(2) or match.group(3) or ""
        mark = _PUNCT_ACCENTS[cmd]
        return unicodedata.normalize("NFC", char + mark)

    s = re.sub(
        r"\\(['`^\"~=.])\s*(?:\{\\?([A-Za-z])\}|\\?([A-Za-z]))",
        _replace_punct_accent,
        s,
    )

    # Letter accents: \v{s}, {\v{s}}, \v s, \c{c}, \H{o}, etc.
    def _replace_letter_accent(match: re.Match[str]) -> str:
        cmd = match.group(1)
        char = match.group(2) or match.group(3) or ""
        mark = _LETTER_ACCENTS[cmd]
        return unicodedata.normalize("NFC", char + mark)

    s = re.sub(
        r"\\([uvHckrdb])(?:\{\\?([A-Za-z])\}|\s+\\?([A-Za-z]))",
        _replace_letter_accent,
        s,
    )

    # Special standalone LaTeX letters: \aa, \ae, \oe, \o, \l, \ss, \i, \j.
    def _replace_special_letter(match: re.Match[str]) -> str:
        cmd = match.group(1)
        return _SPECIAL_LATEX_LETTERS[cmd]

    s = re.sub(
        r"\\(aa|AA|ae|AE|oe|OE|o|O|l|L|ss|i|j)(?:\{\}|(?![A-Za-z]))",
        _replace_special_letter,
        s,
    )

    # Escaped LaTeX punctuation and explicit spaces.
    for latex_seq, replacement in (
        (r"\&", "&"),
        (r"\%", "%"),
        (r"\$", "$"),
        (r"\_", "_"),
        (r"\#", "#"),
        (r"\ ", " "),
        ("---", "—"),
        ("--", "–"),
        ("~", " "),
    ):
        s = s.replace(latex_seq, replacement)

    # Strip remaining BibTeX grouping braces and restore literal escaped braces.
    s = s.replace("{", "").replace("}", "")
    s = s.replace(left_brace_token, "{").replace(right_brace_token, "}")

    # Normalize Unicode to NFC and collapse whitespace.
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _to_ascii_alnum(text: str) -> str:
    """Transliterate accented Latin text to lowercase ASCII alphanumeric characters."""
    for src, dst in _ASCII_TRANSLITERATIONS.items():
        text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", ascii_only.lower())


def _split_bibtex_authors_raw(author_field: str) -> list[str]:
    """Split a BibTeX author field on top-level `and` separators (brace depth 0)."""
    if not author_field or not author_field.strip():
        return []

    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(author_field)

    while i < n:
        ch = author_field[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            match = re.match(r"\s+and\s+", author_field[i:], flags=re.IGNORECASE)
            if match:
                parts.append(author_field[start:i].strip())
                i += match.end()
                start = i
                continue
        i += 1

    tail = author_field[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _format_author_display(raw_author: str) -> str:
    """Convert BibTeX author string (`Last, First`) into clean `First Last` display name."""
    cleaned = clean_latex_text(raw_author)
    if not cleaned:
        return ""
    if "," in cleaned:
        segments = [seg.strip() for seg in cleaned.split(",") if seg.strip()]
        if len(segments) == 2:
            return f"{segments[1]} {segments[0]}".strip()
        if len(segments) >= 3:
            # BibTeX format: Last, Suffix, First
            return f"{segments[2]} {segments[0]}, {segments[1]}".strip()
    return cleaned


def _extract_first_author_surname(author_field: str) -> str:
    """Extract normalized lowercase ASCII surname of the first author."""
    raw_authors = _split_bibtex_authors_raw(author_field)
    if not raw_authors:
        return ""
    first = clean_latex_text(raw_authors[0])
    if "," in first:
        surname = first.split(",", 1)[0].strip()
    else:
        tokens = first.split()
        surname = tokens[-1] if tokens else ""
    return _to_ascii_alnum(surname)


def _extract_title_keyword(title_field: str) -> str:
    """Extract the first informative ASCII keyword from the paper title."""
    cleaned = clean_latex_text(title_field)
    if not cleaned:
        return ""
    for src, dst in _ASCII_TRANSLITERATIONS.items():
        cleaned = cleaned.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_title = "".join(ch for ch in decomposed if not unicodedata.combining(ch))

    tokens = re.findall(r"[A-Za-z0-9]+", ascii_title.lower())
    for token in tokens:
        if len(token) >= 2 and token not in _TITLE_STOPWORDS:
            return token
    return tokens[0] if tokens else ""


def derive_paper_id(entry: dict[str, Any]) -> str:
    """Derive canonical lowercase slug `<firstauthor><year><keyword>` matching PaperSchema.id."""
    author_slug = _extract_first_author_surname(str(entry.get("author", "")))
    year_match = re.search(r"\b((?:19|20)\d{2})\b", str(entry.get("year", "")))
    year_slug = year_match.group(1) if year_match else ""
    keyword_slug = _extract_title_keyword(str(entry.get("title", "")))

    slug = f"{author_slug}{year_slug}{keyword_slug}"
    if not slug:
        slug = _to_ascii_alnum(str(entry.get("ID", ""))) or "paper"

    if not re.match(r"^[a-z0-9]", slug):
        slug = f"p{slug}"
    return slug


def _extract_raw_bibtex_blocks(raw_text: str) -> dict[str, str]:
    """Extract verbatim `@type{key, ...}` blocks keyed by lowercased BibTeX citation key."""
    blocks: dict[str, str] = {}
    i = 0
    n = len(raw_text)

    while i < n:
        at_idx = raw_text.find("@", i)
        if at_idx == -1:
            break

        header_match = re.match(
            r"@([A-Za-z][A-Za-z0-9_-]*)\s*([{(])", raw_text[at_idx:]
        )
        if not header_match:
            i = at_idx + 1
            continue

        entry_type = header_match.group(1).lower()
        open_char = header_match.group(2)
        close_char = "}" if open_char == "{" else ")"
        body_start = at_idx + header_match.end()

        depth = 1
        j = body_start
        while j < n and depth > 0:
            ch = raw_text[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
            j += 1

        if depth == 0:
            block = raw_text[at_idx:j].strip()
            if entry_type not in {"comment", "preamble", "string"}:
                key_match = re.match(r"\s*([^,\s]+)\s*,", raw_text[body_start:j])
                if key_match:
                    blocks[key_match.group(1).strip().lower()] = block
            i = j
        else:
            i = at_idx + 1

    return blocks


def _serialize_single_entry(entry: dict[str, Any]) -> str:
    """Fallback BibTeX serializer when verbatim block extraction is unavailable."""
    db = BibDatabase()
    clean_entry = {
        k: str(v)
        for k, v in entry.items()
        if k not in {"raw_bibtex", "arxiv_url"} and v is not None
    }
    clean_entry.setdefault("ID", derive_paper_id(entry))
    clean_entry.setdefault("ENTRYTYPE", "article")
    db.entries = [clean_entry]
    return bibtexparser.dumps(db).strip()


def parse_bibtex_file(path: Path) -> list[dict[str, Any]]:
    """Parse a Zotero-exported `.bib` file and attach verbatim `raw_bibtex` to each entry."""
    raw_text = Path(path).read_text(encoding="utf-8")
    raw_blocks = _extract_raw_bibtex_blocks(raw_text)

    parser = BibTexParser(common_strings=True)
    parser.ignore_nonstandard_types = False
    parser.homogenize_fields = False
    bib_db = bibtexparser.loads(raw_text, parser=parser)

    entries: list[dict[str, Any]] = []
    for raw_entry in bib_db.entries:
        normalized: dict[str, Any] = {}
        for key, value in raw_entry.items():
            if key in {"ID", "ENTRYTYPE"}:
                normalized[key] = value
            else:
                normalized[key.lower()] = value

        cite_key = str(normalized.get("ID", "")).strip().lower()
        normalized["raw_bibtex"] = raw_blocks.get(
            cite_key, _serialize_single_entry(normalized)
        )
        entries.append(normalized)

    return entries


def _extract_arxiv_id(entry: dict[str, Any]) -> str | None:
    """Extract canonical arXiv identifier (without version suffix) if present."""
    candidates: list[str] = []
    for field in ("arxiv_url", "arxiv", "eprint", "url", "journal", "note"):
        val = entry.get(field)
        if val:
            candidates.append(str(val))

    for candidate in candidates:
        # For `eprint`, allow bare IDs only when archiveprefix is arXiv or omitted.
        if candidate == str(entry.get("eprint", "")):
            prefix = str(entry.get("archiveprefix", "")).strip().lower()
            if prefix and prefix != "arxiv":
                continue
        match = _ARXIV_ID_RE.search(candidate)
        if match:
            # Avoid false matches on non-arXiv URLs (e.g., GitHub repo paths).
            if candidate == str(entry.get("url", "")) and "arxiv.org" not in candidate.lower():
                continue
            if candidate == str(entry.get("journal", "")) and "arxiv" not in candidate.lower():
                continue
            if candidate == str(entry.get("note", "")) and "arxiv" not in candidate.lower():
                continue
            raw_id = match.group(1)
            return re.sub(r"v\d+$", "", raw_id, flags=re.IGNORECASE)
    return None


def _extract_doi(entry: dict[str, Any]) -> str | None:
    """Extract bare DOI string (`10.xxxx/...`) if present."""
    for field in ("doi", "url"):
        val = entry.get(field)
        if not val:
            continue
        text = str(val).strip()
        if field == "url" and "doi.org" not in text.lower():
            continue
        match = _DOI_RE.search(text)
        if match:
            return match.group(1).rstrip(".")
    return None


def _normalize_title_for_match(title: str) -> str:
    cleaned = clean_latex_text(title).lower()
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _titles_match(title_a: str, title_b: str, threshold: float = 0.85) -> bool:
    norm_a = _normalize_title_for_match(title_a)
    norm_b = _normalize_title_for_match(title_b)
    if not norm_a or not norm_b:
        return False
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio() >= threshold


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain abstract text from OpenAlex's `abstract_inverted_index`."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            positioned.append((int(pos), str(word)))
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned).strip()


def _http_get(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _query_arxiv(entry: dict[str, Any], timeout: float) -> dict[str, str]:
    """Query arXiv Atom API by arXiv ID or exact title match."""
    arxiv_id = _extract_arxiv_id(entry)
    cleaned_title = clean_latex_text(str(entry.get("title", "")))

    if arxiv_id:
        url = (
            "https://export.arxiv.org/api/query?"
            f"id_list={urllib.parse.quote(arxiv_id)}"
        )
    elif cleaned_title:
        query = urllib.parse.quote(f'ti:"{cleaned_title}"')
        url = f"https://export.arxiv.org/api/query?search_query={query}&max_results=3"
    else:
        return {}

    payload = _http_get(url, timeout=timeout)
    root = ET.fromstring(payload)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    for node in root.findall("atom:entry", ns):
        id_text = (node.findtext("atom:id", default="", namespaces=ns) or "").strip()
        title_text = (
            node.findtext("atom:title", default="", namespaces=ns) or ""
        ).strip()
        if not id_text:
            continue
        if not arxiv_id and not _titles_match(cleaned_title, title_text):
            continue

        matched_id = _ARXIV_ID_RE.search(id_text)
        canonical_id = (
            re.sub(r"v\d+$", "", matched_id.group(1), flags=re.IGNORECASE)
            if matched_id
            else arxiv_id
        )
        updates: dict[str, str] = {}
        if canonical_id:
            updates["arxiv_url"] = f"https://arxiv.org/abs/{canonical_id}"

        summary = (
            node.findtext("atom:summary", default="", namespaces=ns) or ""
        ).strip()
        if summary:
            updates["abstract"] = re.sub(r"\s+", " ", summary)

        doi_node = (node.findtext("arxiv:doi", default="", namespaces=ns) or "").strip()
        if doi_node:
            doi_match = _DOI_RE.search(doi_node)
            if doi_match:
                updates["doi"] = f"https://doi.org/{doi_match.group(1)}"

        published = (
            node.findtext("atom:published", default="", namespaces=ns) or ""
        ).strip()
        year_match = re.match(r"(\d{4})", published)
        if year_match:
            updates["year"] = year_match.group(1)

        return updates

    return {}


def _query_openalex(entry: dict[str, Any], timeout: float) -> dict[str, str]:
    """Query OpenAlex Works API by DOI or title search."""
    doi = _extract_doi(entry)
    cleaned_title = clean_latex_text(str(entry.get("title", "")))

    work: dict[str, Any] | None = None
    if doi:
        encoded_doi = urllib.parse.quote(f"https://doi.org/{doi}", safe=":/")
        url = f"https://api.openalex.org/works/{encoded_doi}"
        data = json.loads(_http_get(url, timeout=timeout).decode("utf-8"))
        if isinstance(data, dict) and data.get("title"):
            work = data
    elif cleaned_title:
        query = urllib.parse.quote(cleaned_title)
        url = f"https://api.openalex.org/works?search={query}&per-page=3"
        data = json.loads(_http_get(url, timeout=timeout).decode("utf-8"))
        for candidate in data.get("results", []):
            if _titles_match(cleaned_title, str(candidate.get("title", ""))):
                work = candidate
                break

    if not work:
        return {}

    updates: dict[str, str] = {}
    work_doi = work.get("doi")
    if isinstance(work_doi, str) and work_doi.startswith("http"):
        updates["doi"] = work_doi

    primary_location = work.get("primary_location") or {}
    source = (
        primary_location.get("source")
        if isinstance(primary_location, dict)
        else None
    )
    if isinstance(source, dict) and source.get("display_name"):
        updates["journal"] = str(source["display_name"]).strip()

    pub_year = work.get("publication_year")
    if isinstance(pub_year, int):
        updates["year"] = str(pub_year)

    abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
    if abstract:
        updates["abstract"] = abstract

    return updates


def enrich_metadata(entry: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    """Enrich a BibTeX entry using arXiv & OpenAlex APIs with graceful offline degradation.

    Never raises on network, timeout, HTTP, or payload parsing errors; emits a
    `RuntimeWarning` and preserves the original entry untouched when lookups fail.
    """
    enriched = copy.deepcopy(entry)

    try:
        arxiv_updates = _query_arxiv(enriched, timeout=timeout)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ET.ParseError,
        ValueError,
    ) as exc:
        warnings.warn(
            f"arXiv enrichment failed ({exc}); keeping original metadata.",
            RuntimeWarning,
            stacklevel=2,
        )
        arxiv_updates = {}

    if arxiv_updates:
        if arxiv_updates.get("arxiv_url") and not enriched.get("arxiv_url"):
            enriched["arxiv_url"] = arxiv_updates["arxiv_url"]
        if arxiv_updates.get("doi") and not enriched.get("doi"):
            enriched["doi"] = arxiv_updates["doi"]
        if arxiv_updates.get("abstract") and not enriched.get("abstract"):
            enriched["abstract"] = arxiv_updates["abstract"]
        if arxiv_updates.get("year") and not enriched.get("year"):
            enriched["year"] = arxiv_updates["year"]

    try:
        openalex_updates = _query_openalex(enriched, timeout=timeout)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        warnings.warn(
            f"OpenAlex enrichment failed ({exc}); keeping original metadata.",
            RuntimeWarning,
            stacklevel=2,
        )
        openalex_updates = {}

    if openalex_updates:
        if openalex_updates.get("doi"):
            enriched["doi"] = openalex_updates["doi"]
        if (
            openalex_updates.get("journal")
            and not enriched.get("journal")
            and not enriched.get("booktitle")
        ):
            enriched["journal"] = openalex_updates["journal"]
        if openalex_updates.get("abstract") and not enriched.get("abstract"):
            enriched["abstract"] = openalex_updates["abstract"]
        if openalex_updates.get("year") and not enriched.get("year"):
            enriched["year"] = openalex_updates["year"]

    return enriched


def _derive_short_name(title: str, authors: list[str], year: int) -> str:
    """Derive a compact display shortName from title prefix or first author."""
    if ":" in title:
        prefix = title.split(":", 1)[0].strip()
        if 2 <= len(prefix) <= 32:
            return prefix
    words = title.split()
    if words:
        candidate = " ".join(words[:3]).strip(".,;:-")
        if len(candidate) <= 32:
            return candidate
    first_surname = authors[0].split()[-1] if authors else "Paper"
    return f"{first_surname} ({year})"


def _is_valid_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _extract_links(entry: dict[str, Any]) -> dict[str, str | None]:
    """Build PaperLinksSchema-compliant links object (`arxiv`, `doi`, `code`, `project`)."""
    arxiv_url: str | None = None
    explicit_arxiv = entry.get("arxiv_url")
    if isinstance(explicit_arxiv, str) and _is_valid_http_url(explicit_arxiv):
        arxiv_url = explicit_arxiv.strip()
    else:
        arxiv_id = _extract_arxiv_id(entry)
        if arxiv_id:
            arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"

    doi_url: str | None = None
    doi = _extract_doi(entry)
    if doi:
        doi_url = f"https://doi.org/{doi}"

    code_url: str | None = None
    project_url: str | None = None
    raw_url = str(entry.get("url", "")).strip()
    if _is_valid_http_url(raw_url):
        lower_url = raw_url.lower()
        if any(host in lower_url for host in ("github.com", "gitlab.com", "bitbucket.org")):
            code_url = raw_url
        elif "arxiv.org" not in lower_url and "doi.org" not in lower_url:
            project_url = raw_url

    return {
        "arxiv": arxiv_url,
        "doi": doi_url,
        "code": code_url,
        "project": project_url,
    }


def _extract_tags(entry: dict[str, Any]) -> list[str]:
    raw_keywords = entry.get("keywords")
    if not raw_keywords:
        return []
    tokens = re.split(r"[,;]+", clean_latex_text(str(raw_keywords)))
    return [tok.strip() for tok in tokens if tok.strip()]


def _parse_year(entry: dict[str, Any]) -> int:
    match = re.search(r"\b((?:19|20)\d{2})\b", str(entry.get("year", "")))
    if match:
        year = int(match.group(1))
        if 1950 <= year <= 2035:
            return year
    return 2024


def _default_architecture_diff(track: str) -> dict[str, Any]:
    vanilla_formula = (
        r"G_\theta(u)(y) = \sum_{k=1}^{p} "
        r"b_k(u(x_1), \dots, u(x_m))\, t_k(y)"
    )

    if track == "operator-baselines":
        return {
            "family": "fno",
            "baseDiagram": "fno",
            "isBaselineOrTheory": False,
            "modifiedBlocks": [],
            "vanillaFormula": vanilla_formula,
            "variantFormula": r"\text{TODO: fill operator forward formula}",
            "blockAnnotations": {},
            "deeponetContrast": {
                "paradigm": "TODO: 說明核心算子範式（如頻域卷積、圖訊息傳遞、注意力機制）",
                "inputHandling": "TODO: 說明輸入函數離散化與編碼方式",
                "discretization": "TODO: 說明離散不變性與解析度外推能力",
                "strengthsVsDeepONet": ["TODO: 相較 DeepONet 的主要優勢"],
                "tradeoffsVsDeepONet": ["TODO: 相較 DeepONet 的主要權衡或限制"],
            },
        }

    default_block = {
        "physics-weak": "loss",
        "basis-nwidth": "trunk",
        "multi-uq": "branch",
        "geometry-hybrid": "geometry",
        "foundation-theory": "fusion",
        "interface-problems": "geometry",
    }.get(track, "branch")

    return {
        "family": "deeponet",
        "baseDiagram": "deeponet",
        "isBaselineOrTheory": False,
        "modifiedBlocks": [default_block],
        "vanillaFormula": vanilla_formula,
        "variantFormula": r"\text{TODO: fill variant architecture formula}",
        "blockAnnotations": {
            default_block: {
                "changeType": "modified",
                "title": "TODO: 模組修改標題",
                "delta": "TODO: 描述相較標準 DeepONet 的核心架構差異",
            }
        },
        "deeponetContrast": None,
    }


def scaffold_paper_yaml(entry: dict[str, Any], track: str) -> dict[str, Any]:
    """Produce a complete PaperSchema-compliant dictionary ready to serialize as YAML."""
    paper_id = derive_paper_id(entry)
    title = clean_latex_text(str(entry.get("title", ""))) or "TODO: Paper Title"

    raw_authors = _split_bibtex_authors_raw(str(entry.get("author", "")))
    authors = [_format_author_display(a) for a in raw_authors]
    authors = [a for a in authors if a] or ["TODO: Add Author"]

    year = _parse_year(entry)
    short_name = _derive_short_name(title, authors, year)

    links = _extract_links(entry)
    venue = (
        clean_latex_text(
            str(
                entry.get("journal")
                or entry.get("booktitle")
                or entry.get("publisher")
                or entry.get("howpublished")
                or ""
            )
        )
        or ("arXiv preprint" if links["arxiv"] else "TODO: Venue")
    )

    bibtex = str(entry.get("raw_bibtex") or _serialize_single_entry(entry)).strip()

    abstract = clean_latex_text(str(entry.get("abstract", "")))
    if abstract:
        summary = (
            "TODO: 撰寫繁體中文論文核心摘要（3–5 句）。\n"
            f"參考英文摘要：{abstract}"
        )
    else:
        summary = "TODO: 撰寫繁體中文論文核心摘要（3–5 句）"

    return {
        "id": paper_id,
        "shortName": short_name,
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "track": track,
        "tags": _extract_tags(entry),
        "links": links,
        "bibtex": bibtex,
        "summary": summary,
        "problemBackground": "TODO: 說明此論文解決的物理／算子學習痛點與研究動機",
        "mathFormulation": {
            "equation": r"\text{TODO: } G_\theta(u)(y) = \dots",
            "explanation": "TODO: 解釋公式中各符號與算子映射含義",
        },
        "architectureDiff": _default_architecture_diff(track),
        "theoryGuarantees": "TODO: 摘要收斂定理、誤差界或實證理論性質",
        "benchmarks": [],
        "limitations": ["TODO: 列出論文方法限制或假設條件"],
        "extensions": ["TODO: 列出後續延伸工作或代表性改進方向"],
        "matrixAttributes": {
            "inputRepresentation": "TODO: 描述輸入表徵（如感測器向量、規則網格、點雲）",
            "discretizationInvariant": "Query-only",
            "complexGeometry": "Moderate",
            "physicsInformed": track == "physics-weak",
            "multiInput": track == "multi-uq",
            "uqSupport": False,
            "dataRequirement": "Medium",
            "complexity": "TODO: 時間／空間複雜度估計",
            "primaryPdes": ["TODO: 主要測試 PDE"],
        },
        "pdeDemoIds": [],
    }


def _dump_paper_yaml(paper: dict[str, Any]) -> str:
    return yaml.dump(
        paper,
        Dumper=_LiteralDumper,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )


def _print_todo_checklist(created: list[Path], skipped: list[Path]) -> None:
    print(f"\nImport complete: {len(created)} created, {len(skipped)} skipped.")
    if created:
        print("\n5-Minute Authoring TODO Checklist:")
        for path in created:
            print(f"  - Edit {path}:")
            print("      1. Fill `summary`, `problemBackground`, and `theoryGuarantees` (Traditional Chinese).")
            print("      2. Fill `mathFormulation` (KaTeX equation + symbol explanation).")
            print("      3. Complete `architectureDiff` (`modifiedBlocks`, `variantFormula`, `blockAnnotations` / `deeponetContrast`).")
            print("      4. Add verified `benchmarks`, `limitations`, `extensions`, and `matrixAttributes`.")
        print("  - Add upstream/downstream lineage edges in `data/edges.yaml`.")
        print("  - Validate everything with `npm run build:corpus && npm test`.")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import Zotero-exported BibTeX (.bib) into Neural Operator Zoo YAML files."
    )
    parser.add_argument(
        "bib_file",
        type=Path,
        help="Path to the Zotero-exported .bib file.",
    )
    parser.add_argument(
        "--track",
        default="foundation-theory",
        help=(
            "Target track ID for scaffolded papers "
            f"(standard tracks: {', '.join(KNOWN_TRACKS)})."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/papers"),
        help="Output directory for generated YAML files (default: data/papers).",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Query arXiv Atom & OpenAlex Works APIs to auto-fill verified metadata.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="HTTP timeout in seconds when --enrich is enabled (default: 5.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing YAML files instead of skipping them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for importing Zotero BibTeX files into paper YAML skeletons."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not args.bib_file.exists():
        print(f"Error: BibTeX file not found: {args.bib_file}", file=sys.stderr)
        return 1

    if args.track not in KNOWN_TRACKS:
        warnings.warn(
            f"Track '{args.track}' is not in standard tracks {KNOWN_TRACKS}.",
            RuntimeWarning,
            stacklevel=2,
        )

    entries = parse_bibtex_file(args.bib_file)
    args.out.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    skipped: list[Path] = []

    for entry in entries:
        working_entry = (
            enrich_metadata(entry, timeout=args.timeout) if args.enrich else entry
        )
        paper_id = derive_paper_id(working_entry)
        target_path = args.out / f"{paper_id}.yaml"

        if target_path.exists() and not args.force:
            print(f"Skipped existing file: {target_path} (use --force to overwrite)")
            skipped.append(target_path)
            continue

        paper = scaffold_paper_yaml(working_entry, track=args.track)
        target_path.write_text(_dump_paper_yaml(paper), encoding="utf-8")
        print(f"Created scaffold: {target_path}")
        created.append(target_path)

    _print_todo_checklist(created, skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
