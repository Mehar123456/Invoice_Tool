"""Centralized logging configuration with API key redaction."""

import logging
import re

_SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,})")


class SecretRedactionFilter(logging.Filter):
    """Redact potential API keys before log records leave the process."""

    def __init__(self, api_key: str = "") -> None:
        super().__init__()
        self._api_key = api_key.strip()

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            msg = record.msg
            if self._api_key and self._api_key in msg:
                msg = msg.replace(self._api_key, "[REDACTED]")
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", msg)
        if record.args:
            redacted_args = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    if self._api_key and self._api_key in arg:
                        arg = arg.replace(self._api_key, "[REDACTED]")
                    arg = _SECRET_PATTERN.sub("[REDACTED]", arg)
                redacted_args.append(arg)
            record.args = tuple(redacted_args)
        return True


def configure_logging(log_level: str = "INFO", api_key: str = "") -> None:
    """Configure root logging once with consistent formatting and secret filtering."""
    root_logger = logging.getLogger()
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger.setLevel(level)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        root_logger.addHandler(handler)

    redactor = SecretRedactionFilter(api_key=api_key)
    for handler in root_logger.handlers:
        if not any(isinstance(f, SecretRedactionFilter) for f in handler.filters):
            handler.addFilter(redactor)
