"""Resumable HTTP fallback for public Hugging Face model snapshots.

Some mirrors serve GET correctly but omit headers required by the Hub's HEAD
request. Pin the commit through the API and verify files before publishing.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime  # noqa: F401 - bootstrap sibling imports


import hashlib
import logging
import os
import re
import shutil
import tempfile
import time
from urllib.parse import quote, urlsplit
from model_cache import CACHE_HUB

import requests
from filelock import FileLock
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def error_details(error: BaseException) -> str:
    """Keep the underlying network/HTTP error which Hub wrappers often hide."""
    parts = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        parts.append(f"{type(error).__name__}: {error}")
        error = error.__cause__ or error.__context__
    return " -> ".join(parts)


def _verify(path: Path, size: int, digest: str, lfs: bool) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    hasher = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        hasher.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest() == digest


def _download_file(session, url: str, target: Path, *, size: int, digest: str, lfs: bool) -> None:
    partial = target.with_name(target.name + ".incomplete")
    if target.is_file() and _verify(target, size, digest, lfs):
        return
    # A failed transfer leaves its partial bytes for the next bounded attempt.
    for attempt in range(1, 4):
        if partial.exists() and partial.stat().st_size >= size:
            if _verify(partial, size, digest, lfs):
                os.replace(partial, target)
                return
            partial.unlink()
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            logger.info(
                "正在连接下载服务器 | 已缓存 %.1f/%.1f MB | 收到响应后显示字节进度",
                offset / 1024**2,
                size / 1024**2,
            )
            with session.get(url, headers=headers, stream=True, timeout=(10, 60)) as response:
                if response.status_code == 416:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError("服务器拒绝续传范围，下一次从头下载")
                response.raise_for_status()
                if response.status_code == 206:
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if (
                        not match
                        or int(match[1]) != offset
                        or int(match[3]) != size
                        or int(match[2]) >= size
                        or int(match[2]) < offset
                    ):
                        raise RuntimeError("服务器续传范围与本地文件不一致")
                    mode = "ab"
                elif response.status_code == 200:
                    # A server may ignore Range; replace instead of appending.
                    offset = 0
                    mode = "wb"
                else:
                    raise RuntimeError(f"下载响应状态异常：{response.status_code}")
                with (
                    partial.open(mode) as stream,
                    tqdm(
                        total=size, initial=offset, unit="B", unit_scale=True, desc=Path(url).name
                    ) as progress,
                ):
                    written = offset
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if not block:
                            continue
                        written += len(block)
                        if written > size:
                            raise RuntimeError("响应内容超过模型文件预期大小")
                        stream.write(block)
                        progress.update(len(block))
            if not _verify(partial, size, digest, lfs):
                if partial.stat().st_size == size:
                    partial.unlink()
                    raise RuntimeError("模型文件哈希校验失败，重新下载")
                raise RuntimeError(f"下载中断：{partial.stat().st_size}/{size} bytes")
            os.replace(partial, target)
            return
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == 3:
                raise RuntimeError(f"文件下载失败：{url}；{error_details(exc)}") from exc
            logger.warning("下载重试 %s/3：%s", attempt, error_details(exc))
            time.sleep(min(attempt, 2))


def _fetch_metadata(session, url: str) -> dict:
    for attempt in range(1, 4):
        try:
            with session.get(url, params={"blobs": "true"}, timeout=(10, 30)) as response:
                response.raise_for_status()
                metadata = response.json()
            if not isinstance(metadata, dict):
                raise RuntimeError("镜像返回了无效的模型元数据")
            return metadata
        except requests.RequestException as exc:
            # Invalid model names or permissions will not recover on retry.
            status = getattr(exc.response, "status_code", None)
            if attempt == 3 or (status is not None and 400 <= status < 500 and status != 429):
                raise
            logger.warning("模型元数据请求重试 %s/3：%s", attempt, error_details(exc))
            time.sleep(min(attempt, 2))


def _file_info(filename: str, row: dict) -> tuple[int, str, bool]:
    if not isinstance(row, dict):
        raise RuntimeError(f"镜像返回的 {filename} 元数据不合法")
    lfs_info = row.get("lfs") or {}
    if not isinstance(lfs_info, dict):
        raise RuntimeError(f"镜像返回的 {filename} 权重校验信息不合法")
    lfs = bool(lfs_info)
    size = lfs_info.get("size", row.get("size"))
    digest = lfs_info.get("sha256") if lfs else row.get("blobId")
    if (
        not isinstance(size, int)
        or size <= 0
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}" if lfs else r"[0-9a-f]{40}", digest)
    ):
        raise RuntimeError(f"镜像缺少 {filename} 的大小或校验信息")
    return size, digest, lfs


def _write_ref(path: Path, commit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as stream:
        stream.write(commit)
        temporary = Path(stream.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def download_public_snapshot(
    repo_id: str,
    filenames: list[str],
    *,
    endpoint: str,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Use standard Hub blobs/snapshots so existing partial downloads resume."""
    endpoint = endpoint.rstrip("/")
    revision = revision or "main"
    location = urlsplit(endpoint)
    if (
        location.scheme != "https"
        or not location.hostname
        or location.username
        or location.password
    ):
        raise ValueError("模型下载地址必须是有效的 HTTPS 地址")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id) or any(
        part in {".", ".."} for part in repo_id.split("/")
    ):
        raise ValueError("模型名称必须是 namespace/model 格式")
    filenames = list(dict.fromkeys(filenames))
    if not filenames:
        raise ValueError("未指定需要下载的模型文件")
    for name in filenames:
        if (
            not name
            or "\\" in name
            or ":" in name
            or name.startswith("/")
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise ValueError(f"模型文件路径不合法：{name}")
    cache_root = Path(cache_dir) if cache_dir is not None else CACHE_HUB
    with requests.Session() as session:
        # Public downloads send no stored HF credentials to mirror/CDN hosts.
        session.headers.update({"User-Agent": "maritime-rag-model-downloader/1.0"})
        metadata_url = f"{endpoint}/api/models/{repo_id}/revision/{quote(revision, safe='')}"
        metadata = _fetch_metadata(session, metadata_url)
        commit = metadata.get("sha", "")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise RuntimeError("镜像没有返回有效模型版本，未开始下载")
        siblings = {
            row["rfilename"]: row
            for row in metadata.get("siblings", [])
            if isinstance(row, dict) and isinstance(row.get("rfilename"), str)
        }
        # Validate every required file before starting a multi-GB transfer.
        file_info = {name: _file_info(name, siblings.get(name, {})) for name in filenames}
        cache = cache_root / ("models--" + repo_id.replace("/", "--"))
        snapshot = cache / "snapshots" / commit
        for filename in filenames:
            size, digest, lfs = file_info[filename]
            destination = snapshot / filename
            blob = cache / "blobs" / digest
            blob.parent.mkdir(parents=True, exist_ok=True)
            lock_path = cache_root / ".locks" / cache.name / (digest + ".lock")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(lock_path), timeout=60):
                if _verify(destination, size, digest, lfs):
                    logger.info("复用已校验缓存：%s", filename)
                    continue
                logger.info("直接下载：%s | %.1f MB | 支持断点续传", filename, size / 1024**2)
                url = f"{endpoint}/{repo_id}/resolve/{commit}/{quote(filename, safe='/')}"
                _download_file(session, url, blob, size=size, digest=digest, lfs=lfs)
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Publish atomically, including when a broken symlink existed.
                temp = destination.with_name(destination.name + ".downloading")
                temp.unlink(missing_ok=True)
                try:
                    os.link(blob, temp)
                except OSError:
                    shutil.copyfile(blob, temp)
                os.replace(temp, destination)
        # Make Hub's offline lookup aware of this fully downloaded snapshot.
        ref = Path(revision)
        if not ref.is_absolute() and ".." not in ref.parts and ":" not in revision:
            ref_path = cache / "refs" / ref
            _write_ref(ref_path, commit)
        return snapshot.resolve()
