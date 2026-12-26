"""Validate declared offline workflows and build deterministic replay plans."""

from collections.abc import Mapping
from heapq import heapify, heappop, heappush
from math import isfinite


def _names(values, label):
    if not isinstance(values, (list, tuple, set, frozenset)) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError(f"{label} must be a collection of nonempty names")
    return sorted(set(values))


def validate_workflow(workflow, *, available_inputs=(), allowed_models=()):
    """Return a JSON-ready version 1 replay plan, or raise ValueError.

    Each stage declares an id, artifact inputs and outputs, model_calls by
    name, and a nonempty budget mapping dimension names to positive finite
    limits. The three name collections on a stage default to empty.
    External artifact names and permitted model names come from the caller.
    """
    if not isinstance(workflow, Mapping) or type(workflow.get("version")) is not int:
        raise ValueError("workflow must declare integer version 1")
    if workflow["version"] != 1:
        raise ValueError("unsupported workflow version")
    stages = workflow.get("stages")
    if not isinstance(stages, (list, tuple)):
        raise ValueError("workflow stages must be a sequence")

    external = set(_names(available_inputs, "available inputs"))
    permitted = set(_names(allowed_models, "allowed models"))
    producers = {}
    by_id = {}
    for stage in stages:
        if not isinstance(stage, Mapping):
            raise ValueError("stage must be a mapping")
        stage_id = stage.get("id")
        if not isinstance(stage_id, str) or not stage_id.strip():
            raise ValueError("stage must declare a nonempty id")
        if stage_id in by_id:
            raise ValueError(f"duplicate stage id {stage_id!r}")
        budget = stage.get("budget")
        if not isinstance(budget, Mapping) or not budget or any(
            not isinstance(key, str)
            or not key.strip()
            or type(limit) not in (int, float)
            or limit <= 0
            or (isinstance(limit, float) and not isfinite(limit))
            for key, limit in budget.items()
        ):
            raise ValueError(f"invalid or missing budget for stage {stage_id!r}")

        inputs = _names(stage.get("inputs", ()), f"inputs for stage {stage_id!r}")
        outputs = _names(stage.get("outputs", ()), f"outputs for stage {stage_id!r}")
        model_calls = _names(
            stage.get("model_calls", ()), f"model calls for stage {stage_id!r}"
        )
        for model in model_calls:
            if model not in permitted:
                raise ValueError(f"unauthorized model {model!r} in stage {stage_id!r}")
        for output in outputs:
            if output in external or output in producers:
                raise ValueError(f"ambiguous output {output!r} in stage {stage_id!r}")
            producers[output] = stage_id
        by_id[stage_id] = {
            "id": stage_id,
            "inputs": inputs,
            "outputs": outputs,
            "budget": dict(sorted(budget.items())),
            "model_calls": model_calls,
        }

    dependents = {stage_id: [] for stage_id in by_id}
    pending = {}
    for stage_id, stage in by_id.items():
        dependencies = set()
        for artifact in stage["inputs"]:
            if artifact in external:
                continue
            if artifact not in producers:
                raise ValueError(f"unavailable input {artifact!r} in stage {stage_id!r}")
            dependencies.add(producers[artifact])
        pending[stage_id] = len(dependencies)
        for producer in dependencies:
            dependents[producer].append(stage_id)

    ready = [stage_id for stage_id, count in pending.items() if count == 0]
    heapify(ready)
    ordered = []
    while ready:
        stage_id = heappop(ready)
        ordered.append(by_id[stage_id])
        for dependent in dependents[stage_id]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heappush(ready, dependent)
    if len(ordered) != len(by_id):
        raise ValueError("workflow contains a dependency cycle")
    return {"version": 1, "stages": ordered}
