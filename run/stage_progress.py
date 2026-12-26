"""Write stage progress to the launcher's terminal, independently of the stage log."""

import os
import sys
from contextlib import contextmanager, nullcontext

from tqdm import tqdm


@contextmanager
def stage_bar(stage, total, unit="题"):
    fd = os.environ.get("AUTOLINK_PROGRESS_FD")
    stream = os.fdopen(int(fd), "w", closefd=False) if fd else nullcontext(sys.stderr)
    with (
        stream as console,
        tqdm(total=total, desc=stage, unit=unit, file=console, dynamic_ncols=True) as bar,
    ):
        if not total:
            bar.set_postfix_str("无待处理任务", refresh=False)
        yield bar


def advance(bar, items):
    """Count only finished iterations, including iterations ending in continue."""
    for item in items:
        yield item
        bar.update()


def track(stage, items, unit="题"):
    with stage_bar(stage, len(items), unit) as bar:
        yield from advance(bar, items)
