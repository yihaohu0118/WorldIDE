"""Bounded WorldIDE execution loop with separate policy and state reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .dsl import Program
from .policy import policy_signature
from .policy_library import PolicyLibrary
from .renderer import AnswerContract, render_native
from .workspace import ExecutionResult, LeafResolver, TypedValue, TypedWorkspace, WorkspaceError


@dataclass(frozen=True)
class RuntimeResult:
    answer: str
    value: TypedValue
    policy_signature: str
    policy_reused: bool
    trace: tuple[dict[str, Any], ...]


class WorldIDERuntime:
    """Execute validated programs without allowing state to cross source histories."""

    def __init__(
        self, *, source_id: str, resolver: LeafResolver,
        policy_library: PolicyLibrary | None = None,
    ) -> None:
        self.workspace = TypedWorkspace(source_id)
        self.resolver = resolver
        self.policy_library = policy_library if policy_library is not None else PolicyLibrary()

    @property
    def source_id(self) -> str:
        return self.workspace.source_id

    def run(
        self, program: Program, *, source_id: str, boundary: float,
        contract: AnswerContract,
    ) -> RuntimeResult:
        if " ".join(str(source_id or "").split()) != self.source_id:
            raise WorkspaceError("runtime source does not match the bound workspace")
        reused = self.policy_library.lookup(program) is not None
        self.policy_library.record_attempt(program)
        execution: ExecutionResult = self.workspace.execute(
            program, boundary=boundary, resolver=self.resolver,
        )
        answer = render_native(execution.value, contract, program=program)
        return RuntimeResult(
            answer=answer,
            value=execution.value,
            policy_signature=policy_signature(program),
            policy_reused=reused,
            trace=execution.trace,
        )
