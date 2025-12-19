from typing import List
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from chains import generate_chain, reflect_chain

REFLECT = "reflect"
GENERATE = "generate"

# ---- STATE MODEL ----
class GraphState(dict):
    messages: List[BaseMessage]
    iteration: int = 0


# ---- NODES ----
def generation_node(state: GraphState):
    state["iteration"] = state.get("iteration", 0) + 1
    response = generate_chain.invoke({"message": state["messages"]})
    return {"messages": state["messages"] + [response], "iteration": state["iteration"]}


def reflection_node(state: GraphState):
    state["iteration"] = state.get("iteration", 0) + 1
    feedback = reflect_chain.invoke({"message": state["messages"]})
    return {"messages": state["messages"] + [HumanMessage(content=feedback.content)], "iteration": state["iteration"]}



# ---- CONDITION LOGIC ----
def should_continue(state: GraphState) -> str:

    messages = state["messages"]
    iteration = state.get("iteration", 0)
    
    # Safety: stop after too many iterations
    if iteration >= 6:
        print(f"Max iterations reached!")
        return "end"
    
    # Find the most recent reflection (HumanMessage)
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            feedback = msg.content.lower()
            print(f"Latest reflection: {feedback[:100]}...")
            
            if "good enough" in feedback:
                print("✅ Approved! Ending.")
                return "end"
            
            break  # Found the latest reflection, stop searching
    
    return "reflect"



# ---- BUILD GRAPH ----
builder = StateGraph(GraphState)

builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)

builder.set_entry_point(GENERATE)

# New API usage:
builder.add_conditional_edges(
    GENERATE,
    should_continue,
    {
        "reflect": REFLECT,
        "end": END,
    }
)

# After reflecting, go back to generate
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print("--------------------------")
print(graph.get_graph().draw_mermaid())
print(graph.get_graph().draw_ascii())
print("--------------------------")

# ---- TEST ----
if __name__ == "__main__":
    print("Hello LangGraph 🚀")

    inputs = {"messages": [
        HumanMessage(content="""
Make this tweet better:

@LangChainAI just released Tool Calling and it's underrated.

Function calling across models now works seamlessly.  
Made a video explaining their latest update.
""")
    ]}

    result = graph.invoke(inputs, config={"recursion_limit": 50})


