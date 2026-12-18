"""GPU-only additions to the private packed bundle after review of the CPU traversal."""
from pathlib import Path

import packed_schedule as plan
from packed_schedule import ROOT, digest


def gpu_files(source, cpu, patch, order, reviewed):
    """Embed the approved order and trainer identities in newly generated source bytes."""
    bind = [(digest(source[ROOT + name]), digest(cpu[ROOT + name])) for name in ("train.py", "train_inputs.py")]
    projections = patch(source[ROOT + "projection_reuse.py"], bind + [
        ("import random\n", "import random\nimport packed_schedule as packed\n"),
        (f'ORDER = "{plan.ORIGINAL_ORDER}"', f'ORDER = "{order}"\nINPUT_SHA = "{reviewed}"'),
        ("order=ORDER)", "order=ORDER,\n                recipe=packed.identity(), inputs_sha256=INPUT_SHA)"),
        ("for _ in range(2):\n            order.shuffle(rows)",
         "for epoch in range(2):\n            packed.shuffle(rows, order, epoch)"),
        ("def validate_audit(result, profile):\n", "def validate_audit(result, profile):\n"
         "    from packed_gpu import check_plan\n    check_plan(result)\n")])
    profile = ("order=reuse.ORDER)", "order=reuse.ORDER,\n"
               "                   recipe=reuse.packed.identity(), inputs_sha256=reuse.INPUT_SHA)")
    strict = patch(source[ROOT + "strict_training.py"], [
        (digest(source[ROOT + "projection_reuse.py"]), digest(projections)), profile])
    comparator = patch(source[ROOT + "compare_reuse.py"], [
        ("499edb24dc65c0b24cde71217d09ca98a2418c79d7f4d810e37f164d1e8651c9", reviewed), profile])
    return {ROOT + "projection_reuse.py": projections, ROOT + "strict_training.py": strict,
            ROOT + "compare_reuse.py": comparator, ROOT + "compare_inputs.py": source[ROOT + "compare_inputs.py"],
            ROOT + "packed_gpu.py": Path(__file__).with_name("packed_gpu.py").read_bytes()}
