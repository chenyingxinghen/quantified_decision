from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from config import pipeline as cfg
from config.research import DIAGNOSTIC_ARMS, DIAGNOSTIC_ID, DIAGNOSTIC_SEEDS
from core.eval.model_evaluation import development_path

ARCHIVE = cfg.ACTIVE_DATA_DIR / 'experiments' / 'model_diagnostics' / DIAGNOSTIC_ID


def file_sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(pending, path)


def archive_path(path: Path) -> Path:
    resolved = development_path(path)
    if resolved != path or not resolved.is_relative_to(ARCHIVE.parent):
        raise ValueError(f'实验产物须在现役诊断目录且不得重解析：{path}')
    return resolved


@contextmanager
def exclusive_run(path: Path):
    with archive_path(path).open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError('此诊断目录已有训练进程；不要启动第二个副本') from exc
        yield


def arm_names():
    return tuple(f'{arm}_s{seed}' for arm in DIAGNOSTIC_ARMS for seed in DIAGNOSTIC_SEEDS)


def checked_files(folder: Path, files: dict[str, str]):
    for name, expected in files.items():
        if Path(name).name != name or file_sha(archive_path(folder / name)) != expected:
            raise ValueError(f'归档摘要不匹配：{folder / name}')


def read_arm(folder: Path, name: str, binding: dict, *, with_scores: bool = False):
    manifest = read_json(archive_path(folder / f'{name}.json'))
    if manifest['binding'] != binding or manifest['arm_seed'] != name:
        raise ValueError(f'模型 {name} 并非基于此折同一候选和训练边界')
    suffix = 'txt' if name.startswith('gbdt_') else 'pt'
    if set(manifest['files']) != {f'{name}.npy', f'{name}.{suffix}'}:
        raise ValueError(f'模型 {name} 缺失归档权重或分数')
    checked_files(folder, manifest['files'])
    if with_scores:
        score = np.load(archive_path(folder / f'{name}.npy'), allow_pickle=False)
        if score.shape != (binding['test_rows'],) or not np.isfinite(score).all():
            raise ValueError(f'{name} 分数未覆盖完整共同候选')
        return manifest, score
    return manifest
