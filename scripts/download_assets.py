"""Download or copy one basic model asset into a local directory."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import urlopen


class AssetAction(str, Enum):
    INSTALLED = "installed"
    SKIPPED = "skipped"
    DRY_RUN = "dry-run"


@dataclass(frozen=True)
class AssetResult:
    source: str
    destination: Path
    action: AssetAction


def _is_url(source: str) -> bool:
    return urlparse(source).scheme in {"http", "https"}


def _source_name(source: str) -> str:
    if _is_url(source):
        name = Path(unquote(urlparse(source).path)).name
    else:
        name = Path(source).name

    if not name or name in {".", ".."}:
        raise ValueError(f"cannot determine an asset filename from: {source}")
    return name


def _remove_path(path: Path) -> None:
    if path.exists() or path.is_symlink():
        path.unlink()


def _materialize(source: str, temporary: Path) -> None:
    if _is_url(source):
        with urlopen(source, timeout=60) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        return

    local_source = Path(source)
    if local_source.is_file():
        shutil.copy2(local_source, temporary)
    else:
        raise FileNotFoundError(f"asset source is not a file: {local_source}")


def fetch_asset(
    source: str,
    output_dir: Path | str,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> AssetResult:
    """Install one asset using a temporary path and atomic final rename."""

    output_dir = Path(output_dir)
    destination = output_dir / _source_name(source)

    if not _is_url(source):
        local_source = Path(source)
        if not local_source.exists():
            raise FileNotFoundError(f"asset source does not exist: {local_source}")
        if local_source.resolve() == destination.resolve():
            raise ValueError("source and destination must be different paths")

    if destination.exists() and not force:
        return AssetResult(source, destination, AssetAction.SKIPPED)

    if dry_run:
        return AssetResult(source, destination, AssetAction.DRY_RUN)

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / f".{destination.name}.tmp-{uuid.uuid4().hex}"
    backup: Path | None = None

    try:
        _materialize(source, temporary)

        if destination.exists():
            backup = output_dir / f".{destination.name}.old-{uuid.uuid4().hex}"
            destination.replace(backup)

        temporary.replace(destination)
    except Exception:
        if backup is not None and backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    else:
        if backup is not None:
            _remove_path(backup)
    finally:
        if temporary.exists() or temporary.is_symlink():
            _remove_path(temporary)

    return AssetResult(source, destination, AssetAction.INSTALLED)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download or copy one Blend model asset.",
    )
    parser.add_argument(
        "--source",
        help="HTTP(S) URL or local model file.",
        default=os.getenv("BLEND_ASSET_SOURCE"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("assets"),
        help="Destination directory (default: assets).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the destination without downloading or writing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing destination assets.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if not args.source:
        parser.error("provide --source")

    try:
        result = fetch_asset(
            args.source,
            args.output_dir,
            dry_run=args.dry_run,
            force=args.force,
        )
        print(
            f"asset: {result.action.value} "
            f"{result.source} -> {result.destination}"
        )
    except Exception as exc:
        print(f"asset setup failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
