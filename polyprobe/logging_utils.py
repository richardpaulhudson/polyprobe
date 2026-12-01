# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from tqdm import tqdm


class TqdmLoggingHandler(logging.StreamHandler[TextIO]):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


def setup_console_logging(*, level: int) -> None:
    """
    Set up console logging for normal library/app usage.
    Safe to call multiple times.
    """

    logger = logging.getLogger("polyprobe")
    logger.setLevel(level)

    logger.propagate = False

    # Avoid adding duplicate console handlers.
    if any(getattr(h, "_is_console_handler", False) for h in logger.handlers):
        return

    console_handler = TqdmLoggingHandler()
    console_handler._is_console_handler = True  # type: ignore[attr-defined]
    console_handler.setLevel(level)
    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    logger.addHandler(console_handler)


@contextmanager
def logging_to_file(
    log_file: Path | str,
    *,
    level: int = logging.INFO,
) -> Generator[None, None, None]:
    """
    Temporarily add a dated file handler for one training/generation run.
    Remove it again when the run finishes.
    """

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    logger = logging.getLogger("polyprobe")
    logger.addHandler(file_handler)

    try:
        yield
    except Exception:
        logger.exception("Run failed.")
        raise
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()
