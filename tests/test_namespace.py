from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_PACKAGE = "op" + "tta_mri"
LEGACY_TOKENS = (
    b"op" + b"tta_mri",
    b"op" + b"tta-mri",
    b"Op" + b"TTA-MRI",
)


def test_project_uses_only_safetta_namespace() -> None:
    assert PROJECT_ROOT.name == "SafeTTA-MRI"
    assert (PROJECT_ROOT / "src" / "safetta_mri" / "__init__.py").is_file()
    assert not (PROJECT_ROOT / "src" / LEGACY_PACKAGE).exists()

    offenders: list[str] = []
    for root in ("src", "tests", "scripts", "schemas", "configs", "protocol", "paper"):
        for path in (PROJECT_ROOT / root).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix.lower()
                not in {
                    ".egg",
                    ".jpeg",
                    ".jpg",
                    ".pdf",
                    ".png",
                    ".pyc",
                    ".pyo",
                    ".so",
                }
            ):
                data = path.read_bytes()
                if any(token in data for token in LEGACY_TOKENS):
                    offenders.append(path.relative_to(PROJECT_ROOT).as_posix())
    assert offenders == []
