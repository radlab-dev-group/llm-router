"""
Custom exception hierarchy for the LLM‑Router library.

All public exceptions inherit from :class:`LLMRouterError`, allowing callers
to catch a single base class for any router‑related failure while still being
able to differentiate specific error conditions when needed.
"""


class LLMRouterError(Exception):
    """
    Base exception for all LLM‑Router‑specific errors.
    """


class AuthenticationError(LLMRouterError):
    """
    Raised when the server returns HTTP 401/403 – invalid or missing token.
    """


class RateLimitError(LLMRouterError):
    """
    Raised when the server returns HTTP 429 – request rate limit exceeded.
    """


class PayloadValidationError(LLMRouterError):
    """
    Raised when the server returns HTTP 400 – malformed request payload.

    Named ``PayloadValidationError`` (and not ``ValidationError``) to avoid
    colliding with :class:`pydantic.ValidationError`, which this library uses
    internally and which application code importing both would easily confuse
    with this one.
    """


class NoArgsAndNoPayloadError(LLMRouterError):
    """
    Raised when a client method receives neither a payload nor required arguments.
    """


#: Deprecated alias kept for backwards compatibility.  ``ValidationError`` was
#: the published name before the rename, which made ``except ValidationError``
#: ambiguous with :class:`pydantic.ValidationError` in any module importing
#: both.  The alias names the *same* class object, so existing ``except``
#: clauses keep working unchanged; new code should catch
#: :class:`PayloadValidationError`.
ValidationError = PayloadValidationError
