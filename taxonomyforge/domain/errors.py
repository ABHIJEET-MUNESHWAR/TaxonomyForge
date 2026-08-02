"""Domain error taxonomy.

One root (`DomainError`) carrying a stable machine-readable `code`, a
`retryable` flag and a structured `details` dict. The GraphQL layer maps `code`
straight into `extensions.code` and the HTTP layer maps it to a status, so a
new error type needs no changes at the edges.
"""

from __future__ import annotations


class DomainError(Exception):
    """Base for everything this service can fail with, on purpose."""

    code = "DOMAIN_ERROR"
    retryable = False

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def as_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }


class ValidationError(DomainError):
    code = "VALIDATION_ERROR"


class TenantNotFoundError(DomainError):
    code = "TENANT_NOT_FOUND"


class TaxonomyNotFoundError(DomainError):
    """The tenant has no promoted taxonomy yet; the read side has nothing to answer with."""

    code = "TAXONOMY_NOT_FOUND"
    retryable = True


class VersionNotFoundError(DomainError):
    code = "VERSION_NOT_FOUND"


class QualityGateFailedError(DomainError):
    """A candidate version scored below the configured thresholds and was rejected."""

    code = "QUALITY_GATE_FAILED"


class NotEnoughDataError(DomainError):
    """Fewer records than a taxonomy can be induced from without overfitting noise."""

    code = "NOT_ENOUGH_DATA"
    retryable = True


class ConvergenceFailedError(DomainError):
    """An iterative method hit its iteration ceiling without meeting tolerance."""

    code = "CONVERGENCE_FAILED"
    retryable = True


class OverrideConflictError(DomainError):
    """Two analyst overrides cannot both hold - e.g. a force-merge onto a blocked node."""

    code = "OVERRIDE_CONFLICT"


class LabelUnavailableError(DomainError):
    """No label survived generation, repair and the deterministic fallback."""

    code = "LABEL_UNAVAILABLE"
    retryable = True


class BudgetExceededError(DomainError):
    """A request asked for more work (or more tokens) than the ceiling allows."""

    code = "BUDGET_EXCEEDED"


class UpstreamUnavailableError(DomainError):
    code = "UPSTREAM_UNAVAILABLE"
    retryable = True
