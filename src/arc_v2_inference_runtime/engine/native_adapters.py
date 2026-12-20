"""Optional backend-specific native modality adapter discovery.

External packages may register entry points in the
``arc_v2_inference_runtime.native_adapters`` group. A factory is called with
``config``, ``model_path`` and ``base_chat_handler`` and returns an adapter
object exposing:

* ``chat_handler``: final llama-cpp-python chat handler (can wrap the base one)
* ``input_modalities``: iterable, e.g. ``{"audio"}`` or ``{"audio", "video"}``
* optionally ``output_modalities`` and ``available``

The runtime never guesses native support from model names. If no adapter
registers a modality, the corresponding fallback is used instead.
"""

from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LoadedNativeAdapter:
    name: str
    instance: Any
    chat_handler: Any
    input_modalities: set[str]
    output_modalities: set[str]
    prepare_messages: Callable[[list[Any]], list[Any]] | None = None


def load_native_adapters(
    *, config: Any, model_path: Path, base_chat_handler: Any | None
) -> tuple[Any | None, list[LoadedNativeAdapter]]:
    """Load optional native modality adapters without making them required."""
    handler = base_chat_handler
    loaded: list[LoadedNativeAdapter] = []
    try:
        entry_points = importlib.metadata.entry_points(
            group="arc_v2_inference_runtime.native_adapters"
        )
    except TypeError:  # Python 3.10 compatibility for backported metadata APIs
        entry_points = importlib.metadata.entry_points().get(
            "arc_v2_inference_runtime.native_adapters", []
        )

    for entry_point in entry_points:
        try:
            factory = entry_point.load()
            adapter = factory(
                config=config,
                model_path=model_path,
                base_chat_handler=handler,
            )
            if getattr(adapter, "available", True) is False:
                continue
            adapter_handler = getattr(adapter, "chat_handler", None)
            prepare = getattr(adapter, "prepare_messages", None)
            if prepare is not None and not callable(prepare):
                raise TypeError("adapter.prepare_messages must be callable")
            # Require the adapter to explicitly bind a handler. Merely declaring
            # `audio` in metadata must never cause the runtime to advertise native
            # audio while the underlying handler is still text/image-only. An
            # adapter may explicitly return the supplied base handler if it has
            # extended it in place.
            if adapter_handler is None:
                logger.warning(
                    "Ignoring native modality adapter %s: it did not explicitly provide chat_handler",
                    entry_point.name,
                )
                continue
            handler = adapter_handler
            input_modalities = {
                str(item).lower()
                for item in getattr(adapter, "input_modalities", set())
            }
            output_modalities = {
                str(item).lower()
                for item in getattr(adapter, "output_modalities", {"text"})
            }
            allowed = {"text", "image", "audio", "video"}
            if not input_modalities <= allowed or not output_modalities <= allowed:
                raise ValueError("adapter declared an unsupported modality name")
            loaded.append(
                LoadedNativeAdapter(
                    name=entry_point.name,
                    instance=adapter,
                    chat_handler=handler,
                    input_modalities=input_modalities,
                    output_modalities=output_modalities,
                    prepare_messages=prepare,
                )
            )
            logger.info(
                "Loaded native modality adapter %s (input=%s output=%s)",
                entry_point.name,
                sorted(input_modalities),
                sorted(output_modalities),
            )
        except Exception:
            logger.exception(
                "Could not load native modality adapter %s", entry_point.name
            )
    return handler, loaded
