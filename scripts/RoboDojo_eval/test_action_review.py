"""Candidate review is shared by geometric and VLA proposals."""
from copy import deepcopy

import pytest

from emerge_icl.records.operation import normalize_operation, query_text
from emerge_icl.review.protocol import ActionRejected, validate_review
from scripts.RoboDojo_eval.test_robodojo_isaac import review


@pytest.mark.parametrize("candidate_is_vla", [True, False])
@pytest.mark.parametrize("field", ["action_next", "action_fit", "action_fit_evidence"])
def test_every_candidate_requires_assessment(candidate_is_vla, field):
    data=review()
    data.pop(field)
    with pytest.raises(ActionRejected, match=field):
        validate_review({"review":data},1,candidate_is_vla=candidate_is_vla)

def test_geometry_on_track_is_reviewed_and_executable():
    assert validate_review({"review":review()},1,candidate_is_vla=False)

def test_archived_review_is_mapped_without_mutating_original():
    old={"assessment":{"vla_next":"lift", "vla_fit":"off_track", "vla_fit_evidence":"opens during lift"}}
    original=deepcopy(old)
    mapped=normalize_operation(old)
    assert mapped["assessment"]=={"action_next":"lift", "action_fit":"off_track", "action_fit_evidence":"opens during lift"}
    assert "opens during lift" in query_text(old)
    assert old==original
