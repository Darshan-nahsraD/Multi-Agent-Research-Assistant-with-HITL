
"""Streamlit interface."""

import streamlit as st

from langgraph.types import Command
from pipeline import build_graph, new_config


st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="wide"
)

st.title("ResearchMind")

st.caption(
    "Multi-Agent Research Assistant | "
    "LangGraph | Human-in-the-Loop"
)

st.write(
    "Search the web, read sources, draft a report "
    "and refine it through critic and human feedback."
)


# Session State

if "result" not in st.session_state:
    st.session_state.result = None

if "workflow" not in st.session_state:
    st.session_state.workflow = None

if "config" not in st.session_state:
    st.session_state.config = None


# Progress Labels

labels = {

    "input_guardrail": "Input validation completed",

    "search": "Web search completed",

    "reader": "Reading sources completed",

    "writer": "Research report generated",

    "critic": "Critic review completed",

    "output_guardrail": "Output validation completed",

    "human_review": "Human review processed",

    "search_failed": "Search unsuccessful"

}


# Execute Workflow

def execute(graph_input):

    st.session_state.result = None

    try:

        with st.status(
            "Research workflow running...",
            expanded=True
        ) as status:

            for update in st.session_state.workflow.stream(
                graph_input,
                config=st.session_state.config,
                stream_mode="updates"
            ):

                for node in update:

                    if node == "__interrupt__":

                        st.write("Waiting for human approval.")

                    else:

                        st.write(
                            labels.get(node, node)
                        )

            snapshot = (
                st.session_state.workflow.get_state(
                    st.session_state.config
                )
            )

            result = dict(snapshot.values)

            if snapshot.interrupts:

                result["__interrupt__"] = (
                    snapshot.interrupts
                )

            st.session_state.result = result

            status.update(
                label=(
                    "Workflow stopped"
                    if result.get("error")
                    else "Research workflow completed"
                ),
                state=(
                    "error"
                    if result.get("error")
                    else "complete"
                )
            )

        return True

    except Exception as e:

        st.exception(e)

        return False


# Research Form

with st.form("research"):

    topic = st.text_area(
        "Research topic",
        max_chars=2000,
        placeholder="Applications of AI in healthcare"
    )

    start = st.form_submit_button(
        "Start research",
        type="primary"
    )


if start:

    st.session_state.workflow = build_graph()

    st.session_state.config = new_config()

    execute({

        "topic": topic,

        "attempt": 0,

        "human_attempt": 0,

        "human_approved": False,

        "error": ""

    })


# Display Results

result = st.session_state.result


if result:

    if result.get("error"):

        st.error(result["error"])


    elif result.get("__interrupt__"):

        review = result["__interrupt__"][0].value

        st.subheader("Draft awaiting your review")

        st.metric(
            "Critic Score",
            f"{review['score']}/10"
        )

        if not review["is_approved"]:

            st.warning(
                "Automated revision limit reached."
            )

        st.markdown(review["report"])

        with st.expander("Critic Feedback"):

            st.write(review["feedback"])


        # Human-in-the-Loop Form

        with st.form("human_review"):

            decision = st.radio(
                "Your decision",
                ["Approve", "Request revision"]
            )

            feedback = st.text_area(
                "Revision feedback",
                max_chars=1900
            )

            submit = st.form_submit_button(
                "Submit decision"
            )


        if submit:

            if (
                decision == "Request revision"
                and not feedback.strip()
            ):

                st.warning(
                    "Please provide revision feedback."
                )

            else:

                response = (
                    "approved"
                    if decision == "Approve"
                    else "Revision requested: " + feedback
                )

                success = execute(
                    Command(resume=response)
                )

                if success:
                    st.rerun()


    elif result.get("human_approved"):

        st.success("Report approved by you.")

        st.markdown(result["report"])

        st.download_button(

            "Download Report",

            result["report"],

            "research_report.md",

            "text/markdown"

        )

    else:

        st.warning(
            "Workflow ended without human approval."
        )
