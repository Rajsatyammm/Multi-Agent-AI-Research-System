from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from agents import (
    CriticPromptOutput,
    WriterPromptOutput,
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain
)

class State(TypedDict):
    topic: str
    search_result: str
    scraped_content: str
    combined_research: str
    writer_report: WriterPromptOutput | None
    critic_report: CriticPromptOutput | None
    count: int
    max_count: int


search_agent = build_search_agent()
reader_agent = build_reader_agent()


def search_node(state: State):
    print("********************************************************************")
    print("************************RUNNING SEARCH NODE*************************")
    print("********************************************************************")
    print(state)
    response = search_agent.invoke({
        "messages": [
            (
                "user",
                f"Find recent, reliable, and detailed information "
                f"about the topic: {state['topic']}"
            )
        ]
    })

    return {
        "search_result": response["messages"][-1].content
    }


def reader_node(state: State):
    print("********************************************************************")
    print("************************RUNNING READER NODE*************************")
    print("********************************************************************")
    print(state)
    response = reader_agent.invoke({
        "messages": [
            (
                "user",
                f"""Based on the following search results about {state['topic']},
                select the most relevant URL and scrape it for deeper content.

                Search Results:
                {state['search_result'][:800]}"""
            )
        ]
    })

    return {
        "scraped_content": response["messages"][-1].content
    }


def combined_node(state: State):
    print("********************************************************************")
    print("********************RUNNING COMBINED NODE***************************")
    print("********************************************************************")
    print(state)
    combined_research = (
        f"SEARCH RESULTS:\n{state['search_result']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )

    return {
        "combined_research": combined_research
    }


def writer_node(state: State):
    print("********************************************************************")
    print("************************RUNNING WRITER NODE*************************")
    print("********************************************************************")
    response = writer_chain.invoke({
        "topic": state["topic"],
        "research": state["combined_research"]
    })

    return {
        "count": state["count"] + 1,
        "writer_report": response
    }


def critic_node(state: State):
    print("********************************************************************")
    print("************************RUNNING CRITIC NODE*************************")
    print("********************************************************************")
    response = critic_chain.invoke({
        "report": state["writer_report"]
    })

    return {
        "critic_report": response
    }


def conditional_node(state: State):
    print("********************************************************************")
    print("**********************RUNNING CONDITIONAL NODE**********************")
    print("********************************************************************")

    critic_score = state["critic_report"].score

    if critic_score >= 6:
        return END

    if state["count"] >= state["max_count"]:
        print("Maximum research attempts reached.")
        return END

    return "search_node"

graph = StateGraph(State)

graph.add_node("search_node", search_node)
graph.add_node("reader_node", reader_node)
graph.add_node("combined_node", combined_node)
graph.add_node("writer_node", writer_node)
graph.add_node("critic_node", critic_node)

graph.add_edge(START, "search_node")
graph.add_edge("search_node", "reader_node")
graph.add_edge("reader_node", "combined_node")
graph.add_edge("combined_node", "writer_node")
graph.add_edge("writer_node", "critic_node")

graph.add_conditional_edges(
    "critic_node",
    conditional_node
)

app = graph.compile(checkpointer=InMemorySaver())


def start_research(topic: str) -> CriticPromptOutput:
    initial_state = {
        "topic": topic,
        "search_result": "",
        "scraped_content": "",
        "combined_research": "",
        "writer_report": None,
        "critic_report": None,
        "count": 0,
        "max_count": 3
    }

    CONFIG = {
        "configurable": {
            "thread_id": 1
        }
    }

    result = app.invoke(initial_state, config=CONFIG)
    return result['writer_report']


if __name__ == "__main__":
    # topic = input("Enter Topic :: ")
    topic = "Indian Solider"
    start_research(topic)
    
