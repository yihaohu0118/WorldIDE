"""Verified symbolic policy registry for bounded WorldIDE programs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

from .dsl import Program
from .policy import policy_signature, policy_template


class PolicyLibraryError(ValueError):
    pass


@dataclass
class PolicyRecord:
    signature: str
    template: dict[str, Any]
    verified_instances: set[str] = field(default_factory=set)
    attempted_executions: int = 0
    verified_successes: int = 0
    verified_failures: int = 0

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["verified_instances"] = sorted(self.verified_instances)
        return value


class PolicyLibrary:
    """Store only policies backed by externally verified program executions."""

    def __init__(self) -> None:
        self._records: dict[str, PolicyRecord] = {}

    def lookup(self, program: Program) -> PolicyRecord | None:
        return self._records.get(policy_signature(program))

    def register_verified(self, program: Program, *, instance_id: str) -> PolicyRecord:
        identity = " ".join(str(instance_id or "").split())
        if not identity:
            raise PolicyLibraryError("verified instance id must be nonempty")
        key = policy_signature(program)
        record = self._records.get(key)
        if record is None:
            record = PolicyRecord(signature=key, template=policy_template(program))
            self._records[key] = record
        record.verified_instances.add(identity)
        return record

    def record_attempt(self, program: Program) -> None:
        record = self.lookup(program)
        if record is not None:
            record.attempted_executions += 1

    def record_verification(self, program: Program, *, passed: bool) -> None:
        record = self.lookup(program)
        if record is None:
            raise PolicyLibraryError("cannot verify an unregistered policy")
        if passed:
            record.verified_successes += 1
        else:
            record.verified_failures += 1

    def public_inventory(self) -> dict[str, Any]:
        return {
            "policies": len(self._records),
            "verified_instances": sum(len(row.verified_instances) for row in self._records.values()),
            "records": [self._records[key].to_dict() for key in sorted(self._records)],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "format": "arr_spatial.worldide_policy_library.v1",
            "records": [self._records[key].to_dict() for key in sorted(self._records)],
        }

    @classmethod
    def from_snapshot(cls, payload: dict[str, Any]) -> "PolicyLibrary":
        if set(payload) != {"format", "records"}:
            raise PolicyLibraryError("policy snapshot fields changed")
        if payload["format"] != "arr_spatial.worldide_policy_library.v1":
            raise PolicyLibraryError("unsupported policy snapshot format")
        if not isinstance(payload["records"], list):
            raise PolicyLibraryError("policy records must be a list")
        library = cls()
        expected = {
            "signature", "template", "verified_instances", "attempted_executions",
            "verified_successes", "verified_failures",
        }
        for raw in payload["records"]:
            if not isinstance(raw, dict) or set(raw) != expected:
                raise PolicyLibraryError("policy record fields changed")
            signature = str(raw["signature"])
            template = raw["template"]
            canonical = json.dumps(
                template, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )
            if canonical != signature:
                raise PolicyLibraryError("policy signature does not match its template")
            instances = raw["verified_instances"]
            if (
                not isinstance(instances, list)
                or any(not isinstance(item, str) or not item.strip() for item in instances)
                or len(instances) != len(set(instances))
            ):
                raise PolicyLibraryError("verified policy instances are malformed")
            counts = [
                raw["attempted_executions"], raw["verified_successes"],
                raw["verified_failures"],
            ]
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts):
                raise PolicyLibraryError("policy counters are malformed")
            if signature in library._records:
                raise PolicyLibraryError("policy snapshot contains a duplicate signature")
            library._records[signature] = PolicyRecord(
                signature=signature, template=template,
                verified_instances=set(instances),
                attempted_executions=counts[0], verified_successes=counts[1],
                verified_failures=counts[2],
            )
        return library
