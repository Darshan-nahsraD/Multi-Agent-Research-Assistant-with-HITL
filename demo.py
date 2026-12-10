
import streamlit as st

SAMPLE_REPORTS = {

    "Applications of AI in Healthcare": {
        "score": 8,
        "report": """
## Introduction

Artificial Intelligence is transforming healthcare
by supporting medical diagnosis, treatment planning
and clinical decision-making.

## Key Findings

### 1. Medical Imaging
AI models can assist doctors in identifying
abnormalities in medical images.

### 2. Drug Discovery
Machine learning can help researchers identify
potential drug candidates.

### 3. Personalized Medicine
AI can support treatment recommendations based
on individual patient characteristics.

### 4. Limitations
Data privacy, model bias and clinical reliability
remain important challenges.

## Conclusion

AI has significant potential in healthcare,
but human oversight and clinical validation
remain essential.
""",
        "feedback": """
Strengths:
- Clear report structure.
- Covers applications and limitations.

Areas to Improve:
- Include quantitative evidence.
- Include verified research citations.
"""
    },

    "RAG vs Fine-Tuning": {
        "score": 9,
        "report": """
## Introduction

Retrieval-Augmented Generation (RAG) and
Fine-Tuning are two approaches for improving
the usefulness of Large Language Models.

## Key Findings

### 1. Retrieval-Augmented Generation

RAG retrieves relevant external information
and provides it to the LLM during inference.

### 2. Fine-Tuning

Fine-Tuning adapts model parameters by training
the model on additional data.

### 3. Comparison

| RAG | Fine-Tuning |
|---|---|
| Retrieves external knowledge | Updates model parameters |
| No model retraining required | Requires training |
| Easier knowledge updates | Useful for behavior adaptation |
| Can provide source references | Does not inherently cite sources |

## Conclusion

RAG is suitable for applications requiring
frequently updated knowledge, while Fine-Tuning
is useful for adapting model behavior.

Both approaches can also be combined.
""",
        "feedback": """
Strengths:
- Clear technical comparison.
- Explains practical use cases.

Areas to Improve:
- Include implementation examples.
- Compare computational requirements.
"""
    },

    "Future of Agentic AI": {
        "score": 8,
        "report": """
## Introduction

Agentic AI systems combine Large Language Models,
tools and workflow orchestration to perform
multi-step tasks.

## Key Findings

### 1. Tool Calling

AI agents can interact with external tools,
including search engines, databases and APIs.

### 2. Multi-Agent Systems

Specialized agents can collaborate to complete
complex tasks.

### 3. Human-in-the-Loop

Human approval allows users to supervise
important decisions and generated outputs.

### 4. Reliability Challenges

Agent loops, hallucinations, API limits,
security and execution costs remain challenges.

## Conclusion

Agentic AI can automate complex workflows,
but reliable systems require controlled execution,
validation and appropriate human supervision.
""",
        "feedback": """
Strengths:
- Explains important agentic AI concepts.
- Discusses reliability challenges.

Areas to Improve:
- Include real-world case studies.
- Include verified research sources.
"""
    }
}


def render_demo():

    st.info(
        "Demo Mode: This demonstration uses predefined "
        "sample reports. No live API calls are made."
    )

    topic = st.selectbox(
        "Select a sample research topic",
        list(SAMPLE_REPORTS.keys())
    )

    if st.button("Run Sample Demo", type="primary"):

        st.session_state.demo_topic = topic
        st.session_state.demo_approved = False

    selected = st.session_state.get("demo_topic")

    if selected != topic:
        return

    sample = SAMPLE_REPORTS[selected]

    # Simulated workflow

    with st.expander(
        "Research Workflow — Simulation",
        expanded=True
    ):

        stages = [
            "Input Guardrails",
            "Search Agent",
            "Reader Agent",
            "Writer Agent",
            "Critic Agent",
            "Output Guardrails"
        ]

        for stage in stages:
            st.write(f"✅ {stage}")

        st.caption(
            "These stages illustrate the workflow. "
            "Agents are not actually executed in Demo Mode."
        )

    # Sample report

    st.subheader("Sample Research Report")

    st.metric(
        "Illustrative Critic Score",
        f"{sample['score']}/10"
    )

    st.markdown(sample["report"])

    with st.expander("Sample Critic Feedback"):
        st.write(sample["feedback"])

    # Human-in-the-Loop demonstration

    st.subheader("Human-in-the-Loop")

    if not st.session_state.get("demo_approved", False):

        decision = st.radio(
            "Your decision",
            ["Approve", "Request revision"]
        )

        if decision == "Request revision":

            feedback = st.text_area(
                "Enter your revision feedback"
            )

        if st.button("Submit Decision"):

            if decision == "Approve":

                st.session_state.demo_approved = True
                st.rerun()

            elif not feedback.strip():

                st.warning("Please enter feedback.")

            else:

                st.info(
                    "Feedback received. Actual report "
                    "regeneration requires Live Research Mode."
                )

    else:

        st.success("Sample report approved!")

        st.download_button(
            "Download Sample Report",
            sample["report"],
            "sample_research_report.md",
            "text/markdown"
        )
