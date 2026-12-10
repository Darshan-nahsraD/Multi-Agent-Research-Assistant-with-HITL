
"""LangGraph research workflow."""

import re

from typing import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_core.messages import ToolMessage
import time
from groq import RateLimitError

from guardrails import validate_input, validate_output


MAX_ATTEMPTS = 2
MAX_HUMAN_ATTEMPTS = 3
MIN_SCORE = 8


# Shared State

class State(TypedDict, total=False):

    topic: str
    search_results: str
    scraped_content: str

    report: str
    feedback: str
    score: int
    attempt: int

    human_feedback: str
    human_attempt: int
    human_approved: bool
    is_approved: bool

    input_safe: bool
    output_safe: bool

    error: str


# Combine research

def combine_research(state):

    return (
        f"SEARCH RESULTS:\n"
        f"{state['search_results']}\n\n"
        f"SCRAPED CONTENT:\n"
        f"{state['scraped_content']}"
    )


# Extract successful tool responses

def extract_evidence(result):

    evidence = []

    for message in result["messages"]:

        if isinstance(message, ToolMessage):

            content = message.content

            if not isinstance(content, str):
                continue

            if getattr(message, "status", "") == "error":
                continue

            if not validate_output(content):
                continue

            # Preserve actual research sources.
            if "URL:" in content or "Source:" in content:
                evidence.append(content)

    return "\n\n".join(evidence)

def safe_invoke(component, inputs, **kwargs):

    for attempt in range(3):

        try:
            return component.invoke(inputs, **kwargs)

        except RateLimitError as e:

            if attempt == 2:
                raise

            match = re.search(
                r"try again in\s+([\d.]+)s",
                str(e),
                re.IGNORECASE
            )

            wait_time = (
                float(match.group(1)) + 2
                if match else 60
            )

            if wait_time > 60:
                raise

            print(
                f"Rate limit reached. "
                f"Retrying in {wait_time:.1f} seconds...",
                flush=True
            )

            time.sleep(wait_time)

# Build Graph

def build_graph(components=None):

    if components is None:

        from agents import build_components

        components = build_components()

    search_agent, reader_agent, writer_chain, critic_chain = components


    # Input Guardrails

    def input_guardrail_node(state):

        print("Validating input...", flush=True)

        safe = validate_input(state["topic"])

        return {
            "input_safe": safe,
            "error": "" if safe else "Invalid or blocked topic."
        }


    # Search Agent

    def search_node(state):

        print("Search Agent started...", flush=True)

        result = safe_invoke(
            search_agent,
            {
                "messages": [
                    (
                        "user",
                        f"Find reliable information about: "
                        f"{state['topic']}"
                    )
                ]
            },
            config={"recursion_limit": 20}
        )

        text = extract_evidence(result)

        print("Search Agent finished.", flush=True)

        return {
            "search_results": (
                text if text else "No usable search results."
            )
        }


    # Reader Agent

    def reader_node(state):

        print("Reader Agent started...", flush=True)

        if "URL:" not in state["search_results"]:

            return {
                "scraped_content": "No sources available to read."
            }

        result = safe_invoke(
            reader_agent,
            {
                "messages": [
                    (
                        "user",
                        f"Read at most two relevant URLs "
                        f"for {state['topic']}.\n\n"
                        f"{state['search_results']}"
                    )
                ]
            },
            config={"recursion_limit": 20}
        )

        text = extract_evidence(result)

        print("Reader Agent finished.", flush=True)

        return {
            "scraped_content": (
                text if text else "No usable webpage content."
            )
        }


    # Writer

    def writer_node(state):

        attempt = state.get("attempt", 0) + 1

        print(
            f"Writer started: attempt {attempt}",
            flush=True
        )

        report = safe_invoke(writer_chain, {

            "topic": state["topic"],

            "research": combine_research(state),

            "previous_report": state.get("report", ""),

            "feedback": state.get("feedback", ""),

            "human_feedback": state.get(
                "human_feedback", ""
            )

        })

        print("Writer finished.", flush=True)

        return {
            "report": report,
            "attempt": attempt,
            "human_approved": False
        }


    # Critic

    def critic_node(state):

        print("Critic started...", flush=True)

        if not validate_output(state["report"]):

            return {
                "feedback": "Invalid report.",
                "score": 0,
                "is_approved": False
            }

        feedback = safe_invoke(critic_chain, {
            "report": state["report"],

            "research": combine_research(state)

        })

        match = re.search(
            r"^\s*Score:\s*(10|[0-9])\s*/\s*10\b",
            feedback,
            re.M | re.I
        )

        score = int(match.group(1)) if match else 0

        print(
            f"Critic finished: {score}/10",
            flush=True
        )

        return {
            "feedback": feedback,
            "score": score,
            "is_approved": score >= MIN_SCORE
        }


    # Output Guardrails

    def output_guardrail_node(state):

        print("Validating output...", flush=True)

        safe = (
            validate_output(state["report"])
            and validate_output(state["feedback"])
        )

        if not safe:

            return {
                "output_safe": False,
                "report": "",
                "feedback": "",
                "human_approved": False,
                "error": "Unsafe or empty output blocked."
            }

        return {"output_safe": True}


    # Human-in-the-Loop

    def human_review_node(state):

        print("Waiting for human review...", flush=True)

        response = interrupt({

            "report": state["report"],

            "score": state["score"],

            "feedback": state["feedback"],

            "is_approved": state["is_approved"]

        })

        if not isinstance(response, str) or not validate_input(response):

            return {
                "human_approved": False,
                "error": "Invalid human feedback."
            }

        approved = response.strip().lower() == "approved"

        return {

            "human_approved": approved,

            "human_feedback": (
                "" if approved else response.strip()
            ),

            "human_attempt": (
                state.get("human_attempt", 0) + 1
            ),

            "attempt": (
                state["attempt"] if approved else 0
            )

        }


    # Conditional Routing

    def route_input(state):

        return "search" if state["input_safe"] else END


    def route_search(state):

        if "URL:" not in state["search_results"]:
            return "search_failed"

        return "reader"


    def search_failed_node(state):

        return {
            "error": "No usable search results. Check Tavily API access."
        }


    def route_output(state):

        if not state["output_safe"]:
            return END

        if (
            state["is_approved"]
            or state["attempt"] >= MAX_ATTEMPTS
        ):
            return "human_review"

        return "writer"


    def route_human(state):

        if (
            state.get("error")
            or state["human_approved"]
            or state["human_attempt"] >= MAX_HUMAN_ATTEMPTS
        ):
            return END

        return "writer"


    # Graph Construction

    graph = StateGraph(State)

    graph.add_node(
        "input_guardrail", input_guardrail_node
    )

    graph.add_node("search", search_node)
    graph.add_node("search_failed", search_failed_node)
    graph.add_node("reader", reader_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.add_node(
        "output_guardrail", output_guardrail_node
    )

    graph.add_node(
        "human_review", human_review_node
    )


    # Edges

    graph.add_edge(START, "input_guardrail")

    graph.add_conditional_edges(
        "input_guardrail",
        route_input,
        {"search": "search", END: END}
    )

    graph.add_conditional_edges(
        "search",
        route_search,
        {
            "reader": "reader",
            "search_failed": "search_failed"
        }
    )

    graph.add_edge("search_failed", END)
    graph.add_edge("reader", "writer")
    graph.add_edge("writer", "critic")
    graph.add_edge("critic", "output_guardrail")

    graph.add_conditional_edges(
        "output_guardrail",
        route_output,
        {
            "human_review": "human_review",
            "writer": "writer",
            END: END
        }
    )

    graph.add_conditional_edges(
        "human_review",
        route_human,
        {
            "writer": "writer",
            END: END
        }
    )

    return graph.compile(
        checkpointer=MemorySaver()
    )


# Session Configuration

def new_config():

    return {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 60
    }


# Start Research

def start_research(app, topic, config):

    return app.invoke({

        "topic": topic,

        "attempt": 0,

        "human_attempt": 0,

        "human_approved": False,

        "error": ""

    }, config=config)


# Resume Research

def resume_research(app, feedback, config):

    return app.invoke(
        Command(resume=feedback),
        config=config
    )


# Terminal Interface

def run_research_pipeline(topic):

    app = build_graph()
    config = new_config()

    result = start_research(
        app, topic, config
    )

    while result.get("__interrupt__"):

        review = result["__interrupt__"][0].value

        print(review["report"])

        print(
            f"\nCritic Score: {review['score']}/10"
        )

        print(review["feedback"])

        feedback = input(
            "\nType approved or enter feedback: "
        )

        result = resume_research(
            app, feedback, config
        )

    return result


if __name__ == "__main__":

    topic = input("Research topic: ")

    result = run_research_pipeline(topic)

    if result.get("human_approved"):

        print("\nFINAL APPROVED REPORT\n")

        print(result["report"])

    else:

        print(
            result.get("error")
            or "Ended without approval."
        )
