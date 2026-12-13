"""Streamlit UI. Run: streamlit run streamlit_app.py"""
import streamlit as st

from app.graph import build_graph

st.set_page_config(page_title="AI Research Team", page_icon="🔬", layout="wide")
st.title("🔬 AI Research Team")
st.caption("Planner → parallel Researchers (web search) → Writer → Critic review loop • built with LangGraph")


@st.cache_resource
def get_graph():
    return build_graph()


with st.form("research"):
    topic = st.text_input("Research topic", placeholder="e.g. State of solar energy adoption in Pakistan")
    audience = st.selectbox("Audience", ["business decision makers", "investors", "technical team",
                                         "students", "general public"])
    submitted = st.form_submit_button("Start research", type="primary")

if submitted and topic.strip():
    draft = ""
    with st.status("Research team at work…", expanded=True) as status:
        for update in get_graph().stream({"topic": topic, "audience": audience}, stream_mode="updates"):
            for node, data in update.items():
                if node == "planner":
                    st.write("🧭 **Planner** split the topic into:")
                    for q in data["sub_questions"]:
                        st.write(f"  • {q}")
                elif node == "researcher":
                    f = data["findings"][0]
                    st.write(f"🔎 **Researcher** finished: *{f['question']}* ({len(f['sources'])} sources)")
                elif node == "writer":
                    st.write("✍️ **Writer** produced a draft")
                    draft = data["draft"]
                elif node == "critic":
                    st.write("✅ **Critic** approved the report" if data["approved"]
                             else f"🔁 **Critic** requested changes: {data['feedback']}")
        status.update(label="Report ready!", state="complete", expanded=False)

    st.download_button("⬇️ Download report (.md)", draft, file_name="research_report.md")
    st.markdown(draft)
