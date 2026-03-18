from __future__ import annotations

import os
from typing import Optional, Union

from ..codecache import cache_dir, get_path, write, write_atomic


def chipyard_dump_path() -> Optional[str]:
    dump_path = os.environ.get("TRITON_CHIPYARD_DUMP_PATH", "").strip()
    if not dump_path:
        return None
    os.makedirs(dump_path, exist_ok=True)
    return dump_path


def chipyard_artifact_dir() -> str:
    return chipyard_dump_path() or cache_dir()


def chipyard_write(
    content: Union[str, bytes],
    extension: str,
    *,
    extra: str = "",
    hash_type: str = "code",
    key: Optional[str] = None,
) -> tuple[str, str]:
    dump_path = chipyard_dump_path()
    if dump_path is not None:
        return write(
            content,
            extension,
            extra=extra,
            hash_type=hash_type,
            specified_dir=dump_path,
            key=key,
        )
    return write(content, extension, extra=extra, hash_type=hash_type, key=key)


def chipyard_get_path(basename: str, extension: str) -> tuple[str, str, str]:
    dump_path = chipyard_dump_path()
    if dump_path is not None:
        return get_path(basename, extension, specified_dir=dump_path)
    return get_path(basename, extension)


def chipyard_named_path(filename: str) -> Optional[str]:
    dump_path = chipyard_dump_path()
    if dump_path is None:
        return None
    os.makedirs(dump_path, exist_ok=True)
    return os.path.join(dump_path, filename)


def chipyard_named_write(content: Union[str, bytes], filename: str) -> str:
    named_path = chipyard_named_path(filename)
    if named_path is not None:
        write_atomic(named_path, content, make_dirs=True)
        return named_path
    extension = filename.rsplit(".", 1)[-1]
    return chipyard_write(content, extension)[1]
