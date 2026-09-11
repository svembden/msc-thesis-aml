import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_DIR = Path("logs")
_LOG_FILE = _LOG_DIR / "msc_thesis.log"
_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)s:%(funcName)s  %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class _WinRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that closes the file before renaming on Windows.

    The default handler keeps the file open during os.rename, which raises
    PermissionError (WinError 32) when any other process also has it open.
    Closing first releases our own handle so the rename can succeed.
    """

    def doRollover(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        super().doRollover()


def _setup() -> None:
    root = logging.getLogger()
    if root.handlers:
        return

    _LOG_DIR.mkdir(exist_ok=True)
    root.setLevel(logging.DEBUG)

    fmt = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)

    fh = _WinRotatingFileHandler(
        _LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)


_setup()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
