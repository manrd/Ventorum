# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check release citation metadata against the package metadata."""

import json
import tomllib
from pathlib import Path

import ventorum

ROOT = Path(__file__).resolve().parents[1]


def _cff_scalar_fields(text):
    """Read the top-level scalar fields when a YAML parser is not installed."""
    fields = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        key, separator, value = line.partition(":")
        assert separator, f"Invalid CFF field: {line!r}"
        value = value.strip()
        if value:
            assert key not in fields, f"Duplicate CFF field: {key}"
            fields[key] = json.loads(value) if value.startswith('"') else value
    return fields


def _citation():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        return _cff_scalar_fields(text)
    return yaml.safe_load(text)


def _zenodo():
    return json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))


def _project():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)["project"]


def test_citation_and_zenodo_parse():
    cff, zenodo = _citation(), _zenodo()
    assert isinstance(cff, dict)
    assert isinstance(zenodo, dict)
    assert cff["cff-version"] == "1.2.0"
    assert cff["title"] == zenodo["title"] == "Ventorum"
    assert cff["type"] == zenodo["upload_type"] == "software"
    assert cff["message"]
    assert cff["abstract"] == zenodo["description"]
    assert cff["repository-code"] == "https://github.com/manrd/Ventorum"
    assert {"identifier": cff["repository-code"], "relation": "isSupplementTo", "scheme": "url"} in zenodo["related_identifiers"]


def test_release_versions_match():
    assert _citation()["version"] == _zenodo()["version"] == _project()["version"] == ventorum.__version__


def test_release_licenses_match():
    license_id = _project()["license"]
    assert _citation()["license"] == license_id == "MIT"
    # Zenodo uses lowercase license identifiers.
    assert _zenodo()["license"].upper() == license_id


def test_citation_fields_without_yaml():
    fields = _cff_scalar_fields((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    for key in ("cff-version", "title", "version", "license", "repository-code", "abstract"):
        assert fields[key] == _citation()[key]
