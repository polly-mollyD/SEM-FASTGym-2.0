from uuid import uuid4

import pytest

from sem_agent.sheet_plan import plan
from sem_agent.tracker import evaluation_fields
from sem_agent.tracker_schema import HEADERS, FORMULAS


def test_plan():
    record = dict(run_id=str(uuid4()), owner="test", experiment="=text", status="Training")
    rows = [list(HEADERS.values()), ["=1" if k in FORMULAS else "" for k in HEADERS]]
    batch = plan(record, rows)
    assert batch["valueInputOption"] == "RAW" and len(batch["data"]) == 4
    rows[1][:4] = list(record.values())
    assert plan(record, rows)["data"] == []
    with pytest.raises(ValueError, match="Duplicate"):
        plan(record, rows + rows[1:])
    rows[1][4] = ""
    with pytest.raises(ValueError, match="formulas"):
        plan(record, rows)


def test_counts():
    summary = dict(n_episodes=1, exact_success=1, failure_distance=0)
    episodes = [dict(outcome="success", steps=2)]
    fields = evaluation_fields(summary, episodes, 1)
    assert fields["n_left_area"] == 0 and "failure_distance" not in fields
    with pytest.raises(ValueError):
        evaluation_fields(summary, episodes, 2)
    with pytest.raises(ValueError):
        evaluation_fields(dict(summary, exact_success=0), episodes, 1)
