import json

import pytest

from contextos.agent import Agent
from contextos.calculator import calculate
from contextos.rag import Citation, RAGResponse


class ScriptedController:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.states = []

    def generate(self, system, user):
        self.states.append(json.loads(user))
        action = next(self.actions)
        return action if isinstance(action, str) else json.dumps(action)


class FakeRAG:
    def __init__(self, *, abstained=False):
        self.calls = []
        self.abstained = abstained

    def ask(self, question, **kwargs):
        self.calls.append(question)
        if self.abstained:
            return RAGResponse("Insufficient evidence", abstained=True)
        return RAGResponse("Employees receive twenty days of annual leave.",
                           (Citation("leave:0", "leave.md", "twenty days", 18, 29),))


def tool(name, argument):
    return {"action": "tool", "name": name, "argument": argument}


def final(answer, ids=()):
    return {"action": "final", "answer": answer, "observation_ids": list(ids)}


def test_direct_answer_avoids_retrieval():
    rag = FakeRAG()
    result = Agent(ScriptedController(final("Paris")), rag).run("Capital of France?")
    assert result.status == "completed" and not rag.calls and not result.observations


def test_required_knowledge_tool_rejects_direct_guess():
    result = Agent(ScriptedController(final("made up")), FakeRAG(),
                   required_tool="search_knowledge").run("What is the leave policy?")
    assert result.reason == "required_tool_evidence_missing"


def test_required_knowledge_tool_allows_cited_success():
    controller = ScriptedController(tool("search_knowledge", "leave"), final("20 days", [1]))
    result = Agent(controller, FakeRAG(), required_tool="search_knowledge").run("Leave?")
    assert result.status == "completed"


def test_calculation_uses_tool_result():
    controller = ScriptedController(tool("calculate", "5+7"), final("12", [1]))
    result = Agent(controller, FakeRAG()).run("5+7?")
    assert result.answer == "12" and result.observation_ids == (1,)
    assert controller.states[1]["observations"][0]["result"]["value"] == 12


def test_multi_step_search_then_calculate_preserves_state_and_citations():
    controller = ScriptedController(tool("search_knowledge", "Annual leave allowance?"),
                                    tool("calculate", "20-7"), final("13 days", [1, 2]))
    rag = FakeRAG()
    result = Agent(controller, rag).run("Leave remaining after using seven days?")
    assert result.answer == "13 days"
    assert len(result.observations) == 2
    assert result.observations[0].result["citations"][0]["source"] == "leave.md"
    assert result.observations[1].result == {"value": 13}
    assert len(controller.states[2]["observations"]) == 2


def test_unknown_tool_cannot_execute_and_can_recover():
    controller = ScriptedController(tool("shell", "ls"), tool("calculate", "2+2"), final("4", [2]))
    result = Agent(controller, FakeRAG()).run("2+2?")
    assert result.status == "completed"
    assert result.observations[0].result == {"error": "unknown_tool"}


def test_abstained_rag_cannot_be_cited_as_success():
    result = Agent(ScriptedController(tool("search_knowledge", "secret"), final("guessed", [1])),
                   FakeRAG(abstained=True)).run("secret?")
    assert result.status == "abstained" and result.reason == "invalid_observation_reference"


def test_fabricated_observation_id_is_rejected():
    result = Agent(ScriptedController(final("made up", [99])), FakeRAG()).run("question")
    assert result.reason == "invalid_observation_reference"


def test_tool_result_must_be_referenced():
    result = Agent(ScriptedController(tool("calculate", "1+1"), final("2")), FakeRAG()).run("1+1")
    assert result.reason == "missing_successful_tool_evidence"


def test_duplicate_tool_call_stops():
    controller = ScriptedController(tool("calculate", "1+1"), tool("calculate", "1+1"))
    assert Agent(controller, FakeRAG()).run("1+1").reason == "duplicate_tool_call"


def test_step_limit_stops():
    controller = ScriptedController(tool("calculate", "1+1"))
    assert Agent(controller, FakeRAG(), max_steps=1).run("1+1").reason == "step_limit"


def test_invalid_json_stops():
    assert Agent(ScriptedController("not-json"), FakeRAG()).run("question").reason == "invalid_action"


def test_structured_controller_receives_action_schema():
    class StructuredController(ScriptedController):
        def generate_structured(self, system, user, schema):
            assert "oneOf" in schema
            return self.generate(system, user)

    result = Agent(StructuredController(tool("calculate", "2+3"), final("5", [1])), FakeRAG()).run("2+3?")
    assert result.answer == "5"


def test_state_is_not_shared_across_requests():
    controller = ScriptedController(final("one"), final("two"))
    agent = Agent(controller, FakeRAG())
    agent.run("first")
    agent.run("second")
    assert all(state["observations"] == [] for state in controller.states)


@pytest.mark.parametrize("expression, expected", [("5+7", 12), ("(2+3)*4", 20), ("-3/2", -1.5)])
def test_calculator_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize("expression", ["__import__('os')", "2**1000", "[1,2]", "x", "True", "1e100", "1/0"])
def test_calculator_rejects_unsupported_or_unsafe_expressions(expression):
    with pytest.raises((ValueError, SyntaxError, ArithmeticError)):
        calculate(expression)
