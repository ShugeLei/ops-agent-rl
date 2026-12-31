"""Ensure every contract.<field> and policy.<field> in ops_agent/policy.py
exists as an annotated field on ShipperContract or BrokeragePolicy."""
import dataclasses
import re
from pathlib import Path

from ops_agent.contracts import BrokeragePolicy, ShipperContract

POLICY_PY = Path(__file__).resolve().parents[1] / "ops_agent" / "policy.py"

CONTRACT_FIELDS = {f.name for f in dataclasses.fields(ShipperContract)}
POLICY_FIELDS = {f.name for f in dataclasses.fields(BrokeragePolicy)}


def _referenced_fields(source: str) -> tuple[set[str], set[str]]:
    contract_refs = set(re.findall(r"contract\.([a-z_0-9]+)", source))
    policy_refs = set(re.findall(r"policy\.([a-z_0-9]+)", source))
    return contract_refs, policy_refs


def test_policy_text_contract_fields_exist_on_shipper_contract():
    source = POLICY_PY.read_text()
    contract_refs, _ = _referenced_fields(source)
    assert contract_refs, "regex found no contract.<field> references — check the pattern"
    missing = contract_refs - CONTRACT_FIELDS
    assert not missing, f"contract fields in policy.py missing from ShipperContract: {sorted(missing)}"


def test_policy_text_policy_fields_exist_on_brokerage_policy():
    source = POLICY_PY.read_text()
    _, policy_refs = _referenced_fields(source)
    assert policy_refs, "regex found no policy.<field> references — check the pattern"
    missing = policy_refs - POLICY_FIELDS
    assert not missing, f"policy fields in policy.py missing from BrokeragePolicy: {sorted(missing)}"
