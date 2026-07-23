"""Project-wide custom exception with rich error context."""

from __future__ import annotations

import sys


def _format_error(error: Exception, error_detail: sys) -> str:
    """Build a message naming the file and line where the error occurred."""
    _, _, exc_tb = error_detail.exc_info()
    if exc_tb is None:
        return f"Error: {error}"

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    return f"Error in {file_name}, line {line_number}: {error}"


class CustomException(Exception):
    """Wraps any exception with file/line context.

    Usage:
        try:
            ...
        except Exception as e:
            raise CustomException(e, sys) from e
    """

    def __init__(self, error: Exception, error_detail: sys = sys) -> None:
        super().__init__(str(error))
        self.error_message = _format_error(error, error_detail)

    def __str__(self) -> str:
        return self.error_message


class DataValidationError(CustomException):
    """Raised when the input dataset fails schema or sanity checks."""


class ConfigError(CustomException):
    """Raised when a configuration file is missing or fails validation."""
