"""Blend error types."""


class BlendError(Exception):
    """Base class for expected Blend failures."""


class ContractError(ValueError, BlendError):
    """A domain value violates its contract."""


class IngressError(ValueError, BlendError):
    """An inbound event cannot be converted into a request batch."""
