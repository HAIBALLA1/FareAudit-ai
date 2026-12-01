"""Safe error codes shared by orchestration and the API."""


class InvestigationError(Exception):
    def __init__(self, code: str, *, retries: int = 0):
        self.code = code
        self.retries = retries
        super().__init__(code)
