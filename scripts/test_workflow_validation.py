import unittest

from scripts.workflow_validation import validate_workflow


def stage(name, inputs=(), outputs=(), model_calls=()):
    return {
        "id": name,
        "inputs": inputs,
        "outputs": outputs,
        "budget": {"seconds": 3},
        "model_calls": model_calls,
    }


def validate(*stages, allowed_models=()):
    return validate_workflow(
        {"version": 1, "stages": stages},
        available_inputs=("source",),
        allowed_models=allowed_models,
    )


class WorkflowValidationTests(unittest.TestCase):
    def test_valid_dag_replays_in_canonical_order(self):
        prepare = stage("prepare", ("source",), ("prepared",))
        review = stage("review", ("prepared",), ("reviewed",), ("local-demo",))
        count = stage("count", ("prepared",), ("counts",))
        report = stage("report", ("reviewed", "counts"), ("summary",))
        first = validate(report, review, count, prepare, allowed_models=("local-demo",))
        second = validate(prepare, count, report, review, allowed_models=("local-demo",))
        self.assertEqual(first, second)
        self.assertEqual(
            [item["id"] for item in first["stages"]],
            ["prepare", "count", "review", "report"],
        )
        self.assertEqual(first["stages"][2]["model_calls"], ["local-demo"])

    def test_cycle(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate(stage("a", ("y",), ("x",)), stage("b", ("x",), ("y",)))

    def test_unavailable_input(self):
        with self.assertRaisesRegex(ValueError, "unavailable input.*absent"):
            validate(stage("report", ("absent",)))

    def test_missing_budget(self):
        unbudgeted = stage("report")
        del unbudgeted["budget"]
        with self.assertRaisesRegex(ValueError, "budget.*report"):
            validate(unbudgeted)

    def test_unauthorized_model_call(self):
        with self.assertRaisesRegex(ValueError, "unauthorized model.*private-demo"):
            validate(stage("review", model_calls=("private-demo",)))

    def test_self_produced_input_is_a_cycle(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate(stage("loop", ("result",), ("result",)))

    def test_stage_cannot_shadow_external_input(self):
        with self.assertRaisesRegex(ValueError, "ambiguous output.*source"):
            validate(stage("replace", outputs=("source",)))

    def test_invalid_budgets(self):
        for budget in ({}, {"seconds": -1}, {"seconds": True}, {"seconds": float("nan")}):
            with self.subTest(budget=budget):
                invalid = stage("report")
                invalid["budget"] = budget
                with self.assertRaisesRegex(ValueError, "budget.*report"):
                    validate(invalid)
