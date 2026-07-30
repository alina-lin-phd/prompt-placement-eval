"""Parallel execution of labeling calls with a progress bar.

Each classification is an independent API call, so conditions run their queries
concurrently. parallel_map preserves input order and shows progress as calls complete.
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_WORKERS = 10

_SUPPRESS_TQDM: bool = False
_thread_local = threading.local()


def suppress_tqdm(val: bool = True) -> None:
    global _SUPPRESS_TQDM
    _SUPPRESS_TQDM = val


def set_progress_cb(cb: "Callable[[str, int, int], None] | None") -> None:
    """Set a per-thread callback invoked after each completed item: cb(desc, done, total)."""
    _thread_local.progress_cb = cb


def parallel_map(func: Callable[[T], R], items: list[T], workers: int, desc: str) -> list[R]:
    """Apply func to each item across a thread pool, preserving order.

    Exceptions propagate to the caller (handled per model/condition upstream).
    """
    results: list[R] = [None] * len(items)  # type: ignore[list-item]
    if not items:
        return results

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_to_index = {pool.submit(func, item): i for i, item in enumerate(items)}
        for future in _progress(as_completed(future_to_index), total=len(items), desc=desc):
            index = future_to_index[future]
            results[index] = future.result()
    return results


_LABEL_WIDTH = 26


def _progress(iterable: Iterable, total: int, desc: str) -> Iterable:
    """Wrap an iterable with a progress bar, one persistent labeled bar per subtask.

    When _SUPPRESS_TQDM is True and a thread-local callback is set, fires the callback
    after each completed item instead. Uses tqdm if available, else a plain fallback.
    """
    if _SUPPRESS_TQDM:
        cb = getattr(_thread_local, "progress_cb", None)
        if cb:
            return _cb_progress(iterable, total, desc, cb)
        return iterable
    label = f"    {desc:<{_LABEL_WIDTH}}"
    try:
        from tqdm import tqdm
        return tqdm(iterable, total=total, desc=label, leave=True)
    except ImportError:
        return _plain_progress(iterable, total, label)


def _cb_progress(iterable: Iterable, total: int, desc: str, cb: Callable) -> Iterable:
    done = 0
    for item in iterable:
        done += 1
        try:
            cb(desc, done, total)
        except Exception:
            pass
        yield item


def _plain_progress(iterable: Iterable, label: str, total: int) -> Iterable:
    count = 0
    width = 24
    for item in iterable:
        count += 1
        filled = int(width * count / total) if total else width
        bar = "#" * filled + "-" * (width - filled)
        print(f"\r{label} [{bar}] {count}/{total}", end="", file=sys.stderr, flush=True)
        yield item
    print(file=sys.stderr)  # newline once complete so each subtask bar persists
