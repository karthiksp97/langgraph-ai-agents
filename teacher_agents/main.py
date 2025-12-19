from typing import List
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from chains import generate_chain, reflect_chain

REFLECT = "reflect"
GENERATE = "generate"


class GraphState(dict):
    messages: List[BaseMessage]

def generate_node(state:GraphState):
    state['iteration'] = state.get('iteration',0) + 1
    response = generate_chain.invoke({"messages":state['message']})
    return {"messages": state["messages"] + [response], "iteration": state["iteration"]}



def reflect_node(state:GraphState):
    state['iteration'] = state.get('iteration',0) + 1
    response = reflect_chain.invoke({"messages":state['message']})
    return {"messages": state["messages"] + [response], "iteration": state["iteration"]}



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



builder = StateGraph(GraphState)

builder.add_node(GENERATE, generate_node)
builder.add_node(REFLECT, reflect_node)

builder.set_entry_point(GENERATE)

builder.add_conditional_edges(
    GENERATE,
    should_continue,
        {
        "reflect": REFLECT,
        "end": END,
    }
)


builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print("--------------------------")
print(graph.get_graph().draw_mermaid())
print(graph.get_graph().draw_ascii())
print("--------------------------")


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