"""Compatibility imports; implementation lives in emerge_icl."""
from emerge_icl.records.operation import (
    observation_view,
    operation_record,
    query_text,

)

from emerge_icl.records.legacy import link_result_assessments, link_follow_up

# Old integrations import this module; current recording uses records.operation.
interaction_record = operation_record
