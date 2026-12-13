"""CLI: python main.py "Impact of AI on freelance software development in 2026" --out report.md"""
import argparse
from pathlib import Path

from app.graph import build_graph


def main():
    parser = argparse.ArgumentParser(description="Multi-agent research report generator")
    parser.add_argument("topic")
    parser.add_argument("--audience", default="business decision makers")
    parser.add_argument("--out", default="report.md")
    args = parser.parse_args()

    graph = build_graph()
    final = {}
    # stream_mode="updates" yields {node_name: update} as each agent finishes
    for update in graph.stream({"topic": args.topic, "audience": args.audience}, stream_mode="updates"):
        for node, data in update.items():
            if node == "planner":
                print("🧭 Plan:")
                for q in data["sub_questions"]:
                    print(f"   • {q}")
            elif node == "researcher":
                f = data["findings"][0]
                print(f"🔎 Researched: {f['question']} ({len(f['sources'])} sources)")
            elif node == "writer":
                print("✍️  Draft written")
                final["draft"] = data["draft"]
            elif node == "critic":
                print("✅ Approved by critic" if data["approved"] else f"🔁 Revision requested: {data['feedback'][:120]}…")

    Path(args.out).write_text(final.get("draft", ""), encoding="utf-8")
    print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
