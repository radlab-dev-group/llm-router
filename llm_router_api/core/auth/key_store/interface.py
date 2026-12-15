"""
Abstract base class for API key stores.

Every concrete store (Vault, Redis, Memory) implements this interface so that
the auth middleware can treat them interchangeably.
"""

from __future__ import annotations

import abc
import asyncio

from typing import Any, Coroutine, Dict, List, Optional, TypeVar

_R = TypeVar("_R")


class KeyStoreInterface(metaclass=abc.ABCMeta):
    """
    Interface that all key stores must implement.

    The store is the single source of truth for API keys — it holds the
    authoritative record for every issued key together with its policy.
    """

    @staticmethod
    def _run_async(coro: Coroutine[Any, Any, _R]) -> _R:
        """
        Run an async coroutine from a synchronous context.

        If a running event loop exists, schedules *coro* on it via
        ``asyncio.run_coroutine_threadsafe``.  Otherwise runs it with
        ``asyncio.run()``.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        import asyncio as _asyncio  # pylint: disable=reimported

        return _asyncio.run_coroutine_threadsafe(
            coro, _asyncio.get_running_loop()
        ).result()

    @abc.abstractmethod
    async def get_key_by_hash(self, key_hash: str) -> Optional[Dict[str, Any]]:
        """
        Look up a key record by its **bcrypt** hash.

        Parameters
        ----------
        key_hash : str
            The bcrypt hash of the plaintext API key (``$2b$…``).

        Returns
        -------
        Optional[ApiKeyRecord]
            The matching record, or ``None`` when the key does not exist.
        """

    @abc.abstractmethod
    def get_key_by_hash_sync(self, key_hash: str) -> Optional[Dict[str, Any]]:
        """
        Synchronous version of :meth:`get_key_by_hash`.

        Call this from synchronous contexts (e.g. Flask ``before_request``).
        Internally dispatches to the async method via the running event loop.
        """

    @abc.abstractmethod
    async def get_key_by_plain(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Look up a key record by its **plaintext** value.

        Concrete stores hash the plaintext and consult the reverse index
        (bcrypt is randomised, so this cannot be a plain equality search).
        """

    @abc.abstractmethod
    def get_key_by_plain_sync(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Synchronous version of :meth:`get_key_by_plain`.
        """

    @abc.abstractmethod
    async def get_key_by_id(self, key_id: str) -> Optional[Dict[str, Any]]:
        """
        Look up a key record by its ``key_id``.

        Parameters
        ----------
        key_id : str
            The unique identifier of the key (e.g. ``"key-001"``).

        Returns
        -------
        Optional[ApiKeyRecord]
            The matching record, or ``None`` when the key does not exist.
        """

    @abc.abstractmethod
    async def create_key(self, record: Dict[str, Any]) -> str:
        """
        Store a new API key.

        Parameters
        ----------
        record : Dict
            Dictionary containing at least ``"key_plain"`` (the raw secret).
            The rest of the record describes policy, expiry, etc.

        Returns
        -------
        str
            The **plaintext** key — returned *only once*, at creation time.

        Notes
        -----
        The concrete store MUST hash the plaintext key (bcrypt) before
        persisting.  The plaintext must *never* be stored.
        """

    @abc.abstractmethod
    async def rotate_key(self, key_id: str, grace_period: int) -> str:
        """
        Rotate (renew) an existing key.

        Parameters
        ----------
        key_id : str
            The key to rotate.
        grace_period : int
            Number of seconds the *old* key remains valid (``grace_until``).

        Returns
        -------
        str
            The new plaintext key (returned once to the caller).

        Notes
        -----
        A rotation **overlaps** instead of cutting over.  The successor inherits
        the policy, the ``policy_override``, the expiry and the metadata, and
        starts with clean rotation state.  The old key is retired —
        ``is_active=False``, ``rotate_at``, ``grace_until``, ``rotated_to`` —
        and must stay **findable by its plaintext** until ``grace_until``: the
        middleware reads ``grace_until`` off exactly the record a plaintext
        lookup returns, so a store that drops the old key's lookup index here
        has rotated with no overlap at all.
        """

    @abc.abstractmethod
    async def disable_key(self, key_id: str) -> None:
        """
        Deactivate (but do not delete) a key by setting ``is_active=False``.

        Parameters
        ----------
        key_id : str
            The key to deactivate.
        """

    @abc.abstractmethod
    async def enable_key(self, key_id: str) -> None:
        """
        Re-activate a previously deactivated key by setting ``is_active=True``.

        Parameters
        ----------
        key_id : str
            The key to activate.
        """

    @abc.abstractmethod
    async def delete_key(self, key_id: str) -> None:
        """
        Deactivate and remove a key.

        Parameters
        ----------
        key_id : str
            The key to delete.
        """

    @abc.abstractmethod
    async def list_keys(self) -> List[Dict[str, Any]]:
        """
        List all key records (for CLI ``auth key list``).

        Returns
        -------
        List[ApiKeyRecord]
        """

    @abc.abstractmethod
    async def update_policy_override(
        self, key_id: str, rate_limit: Optional[int]
    ) -> None:
        """
        Set or clear the ``rate_limit`` policy override on an existing key.

        Parameters
        ----------
        key_id : str
            The key to update.
        rate_limit : Optional[int]
            New per-minute rate limit.  ``None`` clears the override.

        Raises
        ------
        ValueError
            When no key with ``key_id`` exists.

        Notes
        -----
        Works on inactive (disabled) keys as well, so an override can be
        managed before re-enabling a key.  Other ``policy_override`` fields
        are preserved.
        """
