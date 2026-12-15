"""Errors whose message is written for the person using the app."""


class StudioError(Exception):
    """Shown as-is in the UI."""


class DownloadError(StudioError):
    pass


class MediaError(StudioError):
    pass


class LyricsNotFound(StudioError):
    pass


class TokenExpired(StudioError):
    pass


class RateLimited(StudioError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after
