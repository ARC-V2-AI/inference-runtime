"""Compatibility helpers for llama-cpp-python chat handlers."""

from __future__ import annotations

import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)


def create_chat_completion_compatible(
    llama: Any,
    kwargs: dict[str, Any],
    template_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Call llama.cpp chat generation with template kwargs across API versions.

    llama-cpp-python 0.3.36 exposes ``Llama.create_chat_completion`` without a
    ``chat_template_kwargs`` parameter, although native chat handlers (including
    MTMDChatHandler) accept extra keyword arguments and forward them to Jinja.
    Pass template values directly to the configured handler when necessary.
    Newer/future wrappers that explicitly expose ``chat_template_kwargs`` keep
    using the public Llama method.
    """
    template_kwargs = template_kwargs or {}
    if not template_kwargs:
        return llama.create_chat_completion(**kwargs)

    try:
        public_parameters = inspect.signature(llama.create_chat_completion).parameters
    except (TypeError, ValueError):
        public_parameters = {}

    if "chat_template_kwargs" in public_parameters:
        return llama.create_chat_completion(
            **kwargs, chat_template_kwargs=template_kwargs
        )

    handler = getattr(llama, "chat_handler", None)
    if callable(handler):
        # Llama.create_chat_completion normally selects this same handler and
        # supplies the declared generation parameters. The direct call is
        # required only because its public signature rejects the template-only
        # kwargs before it can forward them to MTMDChatHandler.__call__(**kwargs).
        try:
            handler_parameters = inspect.signature(handler).parameters
            accepts_extra = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in handler_parameters.values()
            )
        except (TypeError, ValueError):
            handler_parameters = {}
            accepts_extra = True

        supported_template_kwargs = {
            key: value
            for key, value in template_kwargs.items()
            if accepts_extra or key in handler_parameters
        }
        unsupported = sorted(set(template_kwargs) - set(supported_template_kwargs))
        if unsupported:
            logger.warning(
                "Native chat handler %s does not accept template options %s",
                type(handler).__name__,
                unsupported,
            )

        handler_kwargs = dict(kwargs)
        handler_kwargs.update(supported_template_kwargs)
        return handler(llama=llama, **handler_kwargs)

    logger.warning(
        "The installed llama-cpp-python API does not expose chat_template_kwargs "
        "and no explicit chat_handler is configured; template options %s are "
        "being omitted for this request",
        sorted(template_kwargs),
    )
    return llama.create_chat_completion(**kwargs)
