"""Multi-agent research team in LangGraph.

    START -> planner -> (Send x N, in parallel) researcher -> writer -> critic
                                                            ^            |
                                                            └─ revise ───┘ (until approved or MAX_REVISIONS)

* Planner    - splits the topic into focused sub-questions (structured output)
* Researcher - one instance per sub-question, run in PARALLEL with the Send API;
               searches the web and writes cited notes
* Writer     - turns all notes into a structured markdown report with references
* Critic     - reviews the draft and either approves it or sends feedback for a rewrite
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from app import config
from app.search import web_search


# ---------------- State ----------------
class ResearchState(TypedDict, total=False):
    topic: str
    audience: str
    sub_questions: list[str]
    findings: Annotated[list[dict], operator.add]  # parallel researchers append here
    draft: str
    feedback: str
    revisions: int
    approved: bool


class ResearchTask(TypedDict):
    topic: str
    question: str


# ---------------- Structured outputs ----------------
class Plan(BaseModel):
    sub_questions: list[str] = Field(description="Focused, non-overlapping research questions that together cover the topic")


class Review(BaseModel):
    approved: bool = Field(description="True only if the report is accurate, well-cited, complete and well-structured")
    feedback: str = Field(description="Specific, actionable improvements. Empty if approved.")


PLANNER = ChatPromptTemplate.from_messages([
    ("system", "You are a research lead. Break the topic into {n} focused sub-questions that a "
               "researcher can answer with web searches. Cover: background, current state, key "
               "data/numbers, pros/cons or challenges, and outlook. Avoid overlap."),
    ("human", "Topic: {topic}\nAudience: {audience}"),
])

RESEARCHER = ChatPromptTemplate.from_messages([
    ("system", "You are a meticulous researcher. Using ONLY the search results, write concise "
               "bullet-point notes answering the question. Include concrete facts, numbers and dates. "
               "After each bullet put the source URL in parentheses. If the results are weak, say so."),
    ("human", "Overall topic: {topic}\nQuestion: {question}\n\nSearch results:\n{results}"),
])

WRITER = ChatPromptTemplate.from_messages([
    ("system", "You are a professional analyst writing for: {audience}.\n"
               "Write a well-structured markdown report with: a title, an Executive Summary (3-5 bullets), "
               "sections with clear headings, a 'Key Takeaways' section and a 'References' section.\n"
               "Cite sources inline as [n] using ONLY the numbered source list provided; never invent sources."),
    ("human", "Topic: {topic}\n\nResearch notes:\n{notes}\n\nNumbered sources:\n{sources}\n\n"
              "{revision_block}"),
])

CRITIC = ChatPromptTemplate.from_messages([
    ("system", "You are a demanding editor. Review the report for: factual support by the notes, "
               "citation of claims, coverage of the topic, structure and clarity. Approve only if "
               "it is ready to send to a client."),
    ("human", "Topic: {topic}\n\nResearch notes:\n{notes}\n\nReport:\n{draft}"),
])


# ---------------- Helpers ----------------
def collect_sources(findings: list[dict]) -> list[dict]:
    seen, sources = set(), []
    for f in findings:
        for s in f["sources"]:
            if s["url"] and s["url"] not in seen:
                seen.add(s["url"])
                sources.append(s)
    return sources


def format_notes(findings: list[dict]) -> str:
    return "\n\n".join(f"### {f['question']}\n{f['notes']}" for f in findings)


# ---------------- Graph ----------------
def build_graph(llm=None, search_fn=web_search):
    llm = llm or config.get_llm()

    def planner(state: ResearchState):
        plan = (PLANNER | llm.with_structured_output(Plan)).invoke({
            "topic": state["topic"],
            "audience": state.get("audience", "business decision makers"),
            "n": config.MAX_SUBQUESTIONS,
        })
        return {"sub_questions": plan.sub_questions[: config.MAX_SUBQUESTIONS], "revisions": 0}

    def dispatch(state: ResearchState):
        # Fan out: one researcher per sub-question, executed in parallel.
        return [Send("researcher", {"topic": state["topic"], "question": q}) for q in state["sub_questions"]]

    def researcher(task: ResearchTask):
        try:
            results = search_fn(task["question"])
        except Exception as e:  # one failed search shouldn't kill the whole run
            results = []
            print(f"[search failed] {task['question']}: {e}")
        formatted = "\n\n".join(f"- {r['title']} ({r['url']})\n  {r['content'][:1200]}" for r in results) or "(no results)"
        notes = (RESEARCHER | llm).invoke({**task, "results": formatted}).content
        return {"findings": [{
            "question": task["question"],
            "notes": notes,
            "sources": [{"title": r["title"], "url": r["url"]} for r in results],
        }]}

    def writer(state: ResearchState):
        sources = collect_sources(state["findings"])
        revision_block = ""
        if state.get("feedback"):
            revision_block = (f"This is a REVISION. Previous draft:\n{state['draft']}\n\n"
                              f"Editor feedback to address:\n{state['feedback']}")
        draft = (WRITER | llm).invoke({
            "topic": state["topic"],
            "audience": state.get("audience", "business decision makers"),
            "notes": format_notes(state["findings"]),
            "sources": "\n".join(f"[{i}] {s['title']} - {s['url']}" for i, s in enumerate(sources, 1)),
            "revision_block": revision_block,
        }).content
        return {"draft": draft}

    def critic(state: ResearchState):
        review = (CRITIC | llm.with_structured_output(Review)).invoke({
            "topic": state["topic"], "notes": format_notes(state["findings"]), "draft": state["draft"],
        })
        return {"approved": review.approved, "feedback": review.feedback,
                "revisions": state.get("revisions", 0) + 1}

    def route_after_critic(state: ResearchState):
        if state["approved"] or state["revisions"] > config.MAX_REVISIONS:
            return END
        return "writer"

    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", dispatch, ["researcher"])
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, ["writer", END])
    return g.compile()
