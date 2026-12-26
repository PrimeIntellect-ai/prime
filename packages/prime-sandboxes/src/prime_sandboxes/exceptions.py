"""Custom exceptions for Prime Sandboxes SDK."""

from typing import Optional

from .core.client import APIError, APITimeoutError


class SandboxError(RuntimeError):
    """Common base class for sandbox lifecycle and execution errors."""

    pass


class SandboxFileNotFoundError(APIError):
    """Raised when a file is not found in the sandbox (404)."""

    pass


class SandboxFileTooLargeError(APIError):
    """Raised when a file exceeds the sandbox read size limit (413).

    Read a bounded window via read_file(offset=..., length=...) or use
    download_file() for the full content.
    """

    pass


class SandboxDiskFullError(APIError):
    """Raised when the sandbox filesystem has no space left (507)."""

    pass


class BatchStatusUnsupportedError(APIError):
    """Raised when batch status is unsupported for the requested sandbox runtime."""

    pass


class SandboxNotRunningError(SandboxError):
    """Raised when an operation requires a RUNNING sandbox but it is not running."""

    def __init__(
        self,
        sandbox_id: str,
        status: str | None = None,
        error_type: str | None = None,
        command: str | None = None,
        message: str | None = None,
        *,
        error_message: str | None = None,
        exit_code: int | None = None,
        termination_reason: str | None = None,
        request_id: str | None = None,
    ):
        self.sandbox_id = sandbox_id
        self.status = status
        self.error_type = error_type
        self.error_message = error_message
        self.exit_code = exit_code
        self.termination_reason = termination_reason
        self.request_id = request_id
        self.command = command

        if message:
            msg = message
        elif error_type and error_message:
            msg = f"Sandbox {sandbox_id} failed ({error_type}): {error_message}"
        elif error_type:
            msg = f"Sandbox {sandbox_id} failed ({error_type})"
        elif status:
            msg = f"Sandbox {sandbox_id} is not running (status={status})"
        else:
            msg = f"Sandbox {sandbox_id} is not running"

        if request_id and f"request_id: {request_id}" not in msg:
            msg = f"{msg} (request_id: {request_id})"

        super().__init__(msg)


class SandboxGoneAPIError(SandboxNotRunningError, APIError):
    """SandboxNotRunningError raised where older SDKs raised APIError.

    Transport and file-transfer failures used to surface as APIError; this keeps
    ``except APIError`` handlers working while carrying the sandbox's error context.
    """

    status_code: Optional[int] = None
    code: Optional[str] = None
    retryable: Optional[bool] = None
    body: object = None
    details: Optional[dict] = None

    @property
    def message(self) -> str:  # type: ignore[override]
        return str(self)


class VolumeSyncFailedError(SandboxError):
    """Raised when a volume sync ends FAILED instead of DONE.

    failure is the server's failure code (BUSY, PUBLISH_FAILED, MERGE_FAILED,
    DEADLINE, NODE_ERROR or ROLLBACK_FAILED); None when the server gave none.
    """

    def __init__(self, sandbox_id: str, name: str, failure: Optional[str] = None):
        self.sandbox_id = sandbox_id
        self.volume_name = name
        self.failure = failure
        super().__init__(
            f"Volume sync of '{name}' in sandbox {sandbox_id} failed: {failure or 'unknown'}"
        )


class VolumeSyncSupersededError(SandboxError):
    """Raised when the polled sync is no longer the one this call started.

    Another request began a new sync after this one ended, so this sync's
    outcome can no longer be read; check the volume and sync again.
    """

    def __init__(
        self, sandbox_id: str, name: str, sync_id: Optional[str], current_sync_id: Optional[str]
    ):
        self.sandbox_id = sandbox_id
        self.volume_name = name
        self.sync_id = sync_id
        self.current_sync_id = current_sync_id
        super().__init__(
            f"Volume sync {sync_id} of '{name}' in sandbox {sandbox_id} was replaced by "
            f"sync {current_sync_id} before its result was read"
        )


class CommandTimeoutError(SandboxError):
    """Raised when a command execution times out."""

    def __init__(
        self,
        sandbox_id: str,
        command: str,
        timeout: int,
        *,
        stdout: str = "",
        stderr: str = "",
        elapsed: Optional[float] = None,
    ):
        self.sandbox_id = sandbox_id
        self.command = command
        self.timeout = timeout
        self.stdout = stdout
        self.stderr = stderr
        self.elapsed = elapsed

        # The command and its output stay on attributes only: messages end up
        # in logs and error trackers, and either can contain secrets.
        if elapsed is not None and round(elapsed) < timeout:
            # A deadline upstream of the client (gateway, server) cut the stream short.
            msg = (
                f"Command timed out after {elapsed:.0f}s, before its {timeout}s "
                f"timeout, in sandbox {sandbox_id} (process may still be running)"
            )
        else:
            msg = (
                f"Command timed out after {timeout}s in sandbox {sandbox_id} "
                "(process was killed at the deadline)"
            )
        if stdout or stderr:
            msg += "; partial output is available on .stdout/.stderr"
        super().__init__(msg)


class UploadTimeoutError(SandboxError):
    """Raised when a file upload times out."""

    def __init__(self, sandbox_id: str, file_path: str, timeout: int):
        self.sandbox_id = sandbox_id
        self.file_path = file_path
        self.timeout = timeout
        msg = f"Upload to '{file_path}' timed out after {timeout}s in sandbox {sandbox_id}"
        super().__init__(msg)


class DownloadTimeoutError(SandboxError):
    """Raised when a file download times out."""

    def __init__(self, sandbox_id: str, file_path: str, timeout: int):
        self.sandbox_id = sandbox_id
        self.file_path = file_path
        self.timeout = timeout
        msg = f"Download from '{file_path}' timed out after {timeout}s in sandbox {sandbox_id}"
        super().__init__(msg)


class ReadFileTimeoutError(DownloadTimeoutError, APITimeoutError):
    """Raised when reading a file from a sandbox times out."""

    def __init__(
        self,
        sandbox_id: str,
        file_path: str,
        timeout: int,
        *,
        cause_name: Optional[str] = None,
    ):
        self.sandbox_id = sandbox_id
        self.file_path = file_path
        self.timeout = timeout
        suffix = f" ({cause_name})" if cause_name else ""
        msg = f"Read file timed out after {timeout}s{suffix}: {file_path} (sandbox {sandbox_id})"
        APITimeoutError.__init__(self, msg, sandbox_id=sandbox_id)


class SandboxOOMError(SandboxNotRunningError):
    """Raised when sandbox fails due to out-of-memory."""

    pass


class SandboxTimeoutError(SandboxNotRunningError):
    """Raised when sandbox times out."""

    pass


class SandboxImagePullError(SandboxNotRunningError):
    """Raised when Docker image cannot be pulled."""

    pass


class ProcessOutputLostError(APIError):
    """Raised when a command's complete output cannot be recovered safely."""
