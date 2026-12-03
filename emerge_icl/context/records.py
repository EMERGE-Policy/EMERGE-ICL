"""Compatibility imports for the former context-record helper module."""

from emerge_icl.context.experience import (
    compact,
    load_index,
    materialize,
    reference_entry,
    reference_view,
    select_records,
    words,
)
from emerge_icl.context.history import clean_messages, exchange_spans, packet
from emerge_icl.context.images import image_info, image_part

__all__ = [
    "clean_messages",
    "compact",
    "exchange_spans",
    "image_info",
    "image_part",
    "load_index",
    "materialize",
    "packet",
    "reference_entry",
    "reference_view",
    "select_records",
    "words",
]
