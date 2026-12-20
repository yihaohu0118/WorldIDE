"""Append-only typed memoization for WorldIDE spatial program execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Callable, Mapping

from .dsl import COMPOSE_OPS, LEAF_OPS, Program, ProgramError


class WorkspaceError(ValueError):
    pass


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def signature(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class TypedValue:
    kind: str
    value: Any
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {
            "number", "count", "boolean", "time", "location", "direction",
            "motion", "trajectory", "event", "pattern", "text", "index",
        }:
            raise WorkspaceError("unsupported typed value kind")
        if self.kind == "number":
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise WorkspaceError("number value must be numeric")
            if not math.isfinite(float(self.value)):
                raise WorkspaceError("number value must be finite")
        if self.kind == "count" and (
            isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0
        ):
            raise WorkspaceError("count must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspaceEntry:
    source_id: str
    expression_sha256: str
    dependency_boundary: float | None
    created_as_of: float
    value: TypedValue
    observation_handles: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["value"] = self.value.to_dict()
        return value


@dataclass(frozen=True)
class ExecutionResult:
    value: TypedValue
    trace: tuple[dict[str, Any], ...]


LeafResolver = Callable[[Mapping[str, Any], float], tuple[TypedValue, tuple[str, ...]]]


def depends_on_boundary(node: Any) -> bool:
    if isinstance(node, Mapping):
        if set(node) == {"fraction"}:
            return True
        return any(depends_on_boundary(value) for value in node.values())
    if isinstance(node, list):
        return any(depends_on_boundary(value) for value in node)
    return node in {"current", "history", "last_seen"}


class TypedWorkspace:
    """Cache exact program values without rewriting observations or old results."""

    def __init__(self, source_id: str) -> None:
        self.source_id = " ".join(str(source_id or "").split())
        if not self.source_id:
            raise WorkspaceError("source_id must be nonempty")
        self._entries: dict[tuple[str, float | None], WorkspaceEntry] = {}
        self.events: list[dict[str, Any]] = []

    def _key(self, expression: Mapping[str, Any], boundary: float) -> tuple[str, float | None]:
        return (
            signature(expression),
            float(boundary) if depends_on_boundary(expression) else None,
        )

    def _read(self, expression: Mapping[str, Any], boundary: float) -> WorkspaceEntry | None:
        entry = self._entries.get(self._key(expression, boundary))
        if entry is not None and entry.created_as_of > boundary:
            raise WorkspaceError("workspace attempted to reuse a future result")
        return entry

    def _write(
        self,
        expression: Mapping[str, Any],
        boundary: float,
        value: TypedValue,
        handles: tuple[str, ...],
    ) -> WorkspaceEntry:
        key = self._key(expression, boundary)
        if key in self._entries:
            existing = self._entries[key]
            if existing.value != value or existing.observation_handles != handles:
                raise WorkspaceError("append-only workspace value changed")
            return existing
        if any(not str(item).strip() for item in handles) or len(set(handles)) != len(handles):
            raise WorkspaceError("observation handles must be unique and nonempty")
        entry = WorkspaceEntry(
            source_id=self.source_id,
            expression_sha256=key[0],
            dependency_boundary=key[1],
            created_as_of=float(boundary),
            value=value,
            observation_handles=handles,
        )
        self._entries[key] = entry
        self.events.append({
            "kind": "write", "expression_sha256": key[0],
            "dependency_boundary": key[1], "created_as_of": boundary,
            "value_kind": value.kind,
        })
        return entry

    def execute(
        self, program: Program, *, boundary: float, resolver: LeafResolver
    ) -> ExecutionResult:
        if not math.isfinite(float(boundary)) or boundary < 0:
            raise WorkspaceError("execution boundary must be finite and nonnegative")
        trace: list[dict[str, Any]] = []
        used_handles: set[str] = set()

        def run(node: Mapping[str, Any]) -> TypedValue:
            cached = self._read(node, boundary)
            if cached is not None:
                used_handles.update(cached.observation_handles)
                trace.append({
                    "op": node["op"], "cache": "hit",
                    "expression_sha256": cached.expression_sha256,
                    "value_kind": cached.value.kind,
                })
                return cached.value
            op = str(node["op"])
            if op in LEAF_OPS:
                value, handles = resolver(node, boundary)
                used_handles.update(handles)
            elif op in {"compare", "difference"}:
                left, right = run(node["left"]), run(node["right"])
                handles = tuple(sorted(used_handles))
                if op == "compare":
                    value = TypedValue("boolean", left == right)
                else:
                    if left.kind not in {"number", "count"} or right.kind != left.kind:
                        raise WorkspaceError("difference operands have incompatible kinds")
                    if left.unit != right.unit:
                        raise WorkspaceError("difference operands have incompatible units")
                    value = TypedValue("number", float(left.value) - float(right.value), left.unit)
            elif op in {"nearest", "farthest"}:
                reference = run(node["reference"])
                candidates = [run(item) for item in node["candidates"]]
                handles = tuple(sorted(used_handles))
                vectors = [reference, *candidates]
                if any(
                    item.kind != "location"
                    or not isinstance(item.value, (list, tuple))
                    or not all(isinstance(v, (int, float)) for v in item.value)
                    for item in vectors
                ):
                    raise WorkspaceError("nearest/farthest requires numeric locations")
                origin = tuple(float(v) for v in reference.value)
                if any(len(item.value) != len(origin) for item in candidates):
                    raise WorkspaceError("location dimensions differ")
                distances = [
                    math.dist(origin, tuple(float(v) for v in item.value))
                    for item in candidates
                ]
                selected = (
                    min(range(len(distances)), key=lambda index: (distances[index], index))
                    if op == "nearest"
                    else max(range(len(distances)), key=lambda index: (distances[index], -index))
                )
                value = TypedValue("index", selected)
            else:
                raise ProgramError(f"unsupported runtime operator: {op}")
            entry = self._write(node, boundary, value, tuple(handles))
            trace.append({
                "op": op, "cache": "miss", "expression_sha256": entry.expression_sha256,
                "value_kind": value.kind,
            })
            return value

        return ExecutionResult(run(program.expression), tuple(trace))

    def public_inventory(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "entries": len(self._entries),
            "events": len(self.events),
            "value_kinds": sorted({entry.value.kind for entry in self._entries.values()}),
        }

    def snapshot(self) -> dict[str, Any]:
        """Export validated values without raw observations or model prompts."""

        entries = sorted(
            (entry.to_dict() for entry in self._entries.values()),
            key=lambda item: (
                item["expression_sha256"],
                -1.0 if item["dependency_boundary"] is None else item["dependency_boundary"],
            ),
        )
        return {
            "format": "arr_spatial.worldide_workspace.v1",
            "source_id": self.source_id,
            "entries": entries,
        }

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TypedWorkspace":
        if set(payload) != {"format", "source_id", "entries"}:
            raise WorkspaceError("workspace snapshot fields changed")
        if payload["format"] != "arr_spatial.worldide_workspace.v1":
            raise WorkspaceError("unsupported workspace snapshot format")
        raw_entries = payload["entries"]
        if not isinstance(raw_entries, list):
            raise WorkspaceError("workspace entries must be a list")
        workspace = cls(str(payload["source_id"]))
        expected = {
            "source_id", "expression_sha256", "dependency_boundary",
            "created_as_of", "value", "observation_handles",
        }
        for raw in raw_entries:
            if not isinstance(raw, Mapping) or set(raw) != expected:
                raise WorkspaceError("workspace entry fields changed")
            if str(raw["source_id"]) != workspace.source_id:
                raise WorkspaceError("workspace entry crossed source identity")
            digest = str(raw["expression_sha256"])
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise WorkspaceError("workspace expression signature is malformed")
            boundary = raw["dependency_boundary"]
            if boundary is not None:
                if isinstance(boundary, bool) or not isinstance(boundary, (int, float)):
                    raise WorkspaceError("workspace boundary is malformed")
                boundary = float(boundary)
                if not math.isfinite(boundary) or boundary < 0:
                    raise WorkspaceError("workspace boundary is malformed")
            created = raw["created_as_of"]
            if isinstance(created, bool) or not isinstance(created, (int, float)):
                raise WorkspaceError("workspace creation boundary is malformed")
            created = float(created)
            if not math.isfinite(created) or created < 0:
                raise WorkspaceError("workspace creation boundary is malformed")
            if boundary is not None and created != boundary:
                raise WorkspaceError("boundary-dependent value was created at another boundary")
            value = raw["value"]
            if not isinstance(value, Mapping) or set(value) != {"kind", "value", "unit"}:
                raise WorkspaceError("workspace typed value fields changed")
            typed = TypedValue(
                kind=str(value["kind"]), value=value["value"],
                unit=None if value["unit"] is None else str(value["unit"]),
            )
            handles = raw["observation_handles"]
            if not isinstance(handles, (list, tuple)):
                raise WorkspaceError("workspace observation handles are malformed")
            handles = tuple(str(item) for item in handles)
            if any(not item.strip() for item in handles) or len(set(handles)) != len(handles):
                raise WorkspaceError("workspace observation handles are malformed")
            key = (digest, boundary)
            if key in workspace._entries:
                raise WorkspaceError("workspace snapshot contains a duplicate entry")
            entry = WorkspaceEntry(
                source_id=workspace.source_id, expression_sha256=digest,
                dependency_boundary=boundary, created_as_of=created,
                value=typed, observation_handles=handles,
            )
            workspace._entries[key] = entry
            workspace.events.append({
                "kind": "restore", "expression_sha256": digest,
                "dependency_boundary": boundary, "created_as_of": created,
                "value_kind": typed.kind,
            })
        return workspace
