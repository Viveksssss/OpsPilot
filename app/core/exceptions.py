class OpsPilotError(Exception):
    """Base exception for OpsPilot."""

    def __init__(
        self,
        message: str,
        code: str = "OPSPILOT_ERROR",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ResourceNotFoundError(OpsPilotError):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(
            message=message,
            code="RESOURCE_NOT_FOUND",
            status_code=404,
        )


class PermissionDeniedError(OpsPilotError):
    """Raised when an operation is not permitted."""

    def __init__(self, message: str = "Permission denied") -> None:
        super().__init__(
            message=message,
            code="PERMISSION_DENIED",
            status_code=403,
        )
