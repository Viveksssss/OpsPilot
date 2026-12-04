class ModelProviderError(Exception):
    """
    模型调用异常基类。
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool = False,
        status_code: int | None = None,
    ):
        super().__init__(message)

        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


class ModelAuthenticationError(ModelProviderError):
    pass


class ModelRateLimitError(ModelProviderError):
    pass


class ModelTimeoutError(ModelProviderError):
    pass


class ModelUnavailableError(ModelProviderError):
    pass


class ModelBadRequestError(ModelProviderError):
    pass


class ModelResponseError(ModelProviderError):
    pass