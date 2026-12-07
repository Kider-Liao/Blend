"""Build a deterministic Lambda source bundle without models or tests."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def build_lambda_bundle(
    output: Path | str,
    *,
    project_root: Path | str = PACKAGE_ROOT,
) -> Path:
    project_root = Path(project_root)
    package = project_root / "blend"
    if not package.is_dir():
        raise FileNotFoundError(f"package directory does not exist: {package}")

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path
        for path in package.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix in {".py", ".json", ".typed"}
    )

    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(project_root).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a deterministic Lambda source ZIP.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/blend-lambda.zip"),
    )
    args = parser.parse_args(argv)
    output = build_lambda_bundle(args.output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
