import json

import pytest

from app.models.client import Role
from app.models.router import RouterError, resolve_roles
from tests.models.conftest import FIXTURES, NANO, SUPER, config, models_list


def test_one_match_per_role_resolves() -> None:
    resolved = resolve_roles(models_list(), config())
    assert resolved[Role.READER].model_id == SUPER
    assert resolved[Role.READER].context_window == 1048576
    assert resolved[Role.PLANNER].model_id == SUPER  # Ultra retired on 2026-12-21 (A-55)
    assert resolved[Role.JUDGE].model_id == SUPER
    assert resolved[Role.UTILITY].model_id == NANO
    assert resolved[Role.VISION].model_id == "nvidia/Nemotron-3.5-Super-VL"  # spike S-2
    assert resolved[Role.CODER].model_id == SUPER  # Nemotron 3 Super retires on 2026-11-09
    assert resolved[Role.UTILITY].context_window is None
    assert set(resolved) == set(Role)


def test_two_matches_fail_listing_both() -> None:
    data = [*models_list(), {"id": "nvidia/Nemotron-3.5-Super-VL-FP8", "object": "model"}]
    with pytest.raises(RouterError) as err:
        resolve_roles(data, config())
    assert SUPER in str(err.value)
    assert "nvidia/Nemotron-3.5-Super-VL-FP8" in str(err.value)


def test_no_match_fails() -> None:
    data = [m for m in models_list() if m["id"] != SUPER]
    with pytest.raises(RouterError, match="planner"):
        resolve_roles(data, config())


def test_exact_id_overrides_match() -> None:
    cfg = config()
    data = [*models_list(), {"id": "nvidia/Nemotron-3.5-Super-VL-FP8", "object": "model"}]
    roles = dict(cfg.roles)
    # one model for every role but the utility since the retirements
    for role in (Role.READER, Role.CODER, Role.VISION, Role.PLANNER, Role.JUDGE):
        roles[role] = roles[role].model_copy(update={"exact_id": SUPER})
    resolved = resolve_roles(data, cfg.model_copy(update={"roles": roles}))
    assert resolved[Role.READER].model_id == SUPER


def test_exact_id_must_exist() -> None:
    cfg = config()
    roles = dict(cfg.roles)
    roles[Role.JUDGE] = roles[Role.JUDGE].model_copy(update={"exact_id": "nope/missing"})
    with pytest.raises(RouterError, match="nope/missing"):
        resolve_roles(models_list(), cfg.model_copy(update={"roles": roles}))


def test_shipped_config_resolves_against_the_december_2026_list() -> None:
    """Token Factory retired Super, Ultra and Nano on 2026-12-21 (A-55): every role must still
    resolve against the model list read on 2026-12-28, or the control plane cannot start."""
    listed = json.loads((FIXTURES / "models_list_2026-12-28.json").read_text())["data"]
    resolved = resolve_roles(listed, config())
    assert set(resolved) == set(Role)
    assert resolved[Role.PLANNER].model_id == "nvidia/Nemotron-3.5-Super-VL"
    assert resolved[Role.JUDGE].model_id == "nvidia/Nemotron-3.5-Super-VL"
    assert resolved[Role.UTILITY].model_id == "nvidia/Nemotron-3_5-Lightning"
