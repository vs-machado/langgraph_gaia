import ast
from pathlib import Path


def test_supervisor_prompt_requires_minimal_final_answers() -> None:
    source_path = (
        Path(__file__).parents[1] / "src" / "gaia_agent" / "nodes" / "supervisor.py"
    )
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    assignment = next(
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "SUPERVISOR_SYSTEM_PROMPT"
            for target in node.targets
        )
    )
    prompt = ast.literal_eval(assignment.value)

    assert prompt.startswith("You are the execution agent for a GAIA task.")
    assert "only the requested answer" in prompt
    assert "submitted verbatim as the answer" in prompt
    assert "No reasoning, explanation, labels, preface, source" in prompt
    assert "or repeated answer" in prompt
    assert "unless the question explicitly asks for an explanation" in prompt
    assert "only the value or values in the requested format" in prompt


def test_final_answer_prompt_requires_json_envelope() -> None:
    source_path = (
        Path(__file__).parents[1] / "src" / "gaia_agent" / "nodes" / "supervisor.py"
    )
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    assignment = next(
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "FINAL_ANSWER_SYSTEM_PROMPT"
            for target in node.targets
        )
    )
    prompt = ast.literal_eval(assignment.value)

    assert '{"final_answer":"<answer>"}' in prompt
    assert "without reasoning" in prompt
    assert "Do not include any other JSON keys" in prompt
