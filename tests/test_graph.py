"""Offline test of the full multi-agent flow with a fake LLM and fake search."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app.graph import Plan, Review, build_graph


class FakeLLM(FakeListChatModel):
    reviews: list = []

    def with_structured_output(self, schema, **kwargs):
        if schema is Plan:
            return RunnableLambda(lambda _: Plan(sub_questions=["What is X?", "Why does X matter?"]))
        return RunnableLambda(lambda _: self.reviews.pop(0))


def fake_search(query):
    return [{"title": f"Source for {query}", "url": f"https://example.com/{abs(hash(query))}", "content": "facts"}]


def test_research_flow_runs_parallel_researchers_and_revision_loop():
    llm = FakeLLM(responses=["- note (https://example.com)"] * 2 + ["# Draft 1", "# Draft 2"])
    llm.reviews = [Review(approved=False, feedback="Add numbers"), Review(approved=True, feedback="")]
    out = build_graph(llm=llm, search_fn=fake_search).invoke({"topic": "X"})
    assert len(out["findings"]) == 2          # both researchers ran
    assert out["approved"] is True
    assert out["revisions"] == 2              # one rewrite happened
    assert out["draft"] == "# Draft 2"
