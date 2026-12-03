from typing import Annotated, TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages, AnyMessage

# ---------- 子 agent（Worker）----------
class WorkerState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def math_worker(state: WorkerState):
    # 真实场景这里换成 LLM 调用 / 工具调用
    return {"messages": [("ai", "数学子agent：结果是 42")]}

worker = StateGraph(WorkerState)
worker.add_node("work", math_worker)
worker.add_edge(START, "work")
worker.add_edge("work", END)
worker = worker.compile()

# ---------- 主 agent（Supervisor）----------
class MainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_agent: str

def supervisor(state: MainState):
    last = state["messages"][-1]
    if last.type == "human" and "数学" in last.content:
        return {"next_agent": "math"}
    if last.type == "ai":
        return {"next_agent": "finish"}
    return {"next_agent": "finish"}

def finish(state: MainState):
    return {"next_agent": "finish"}

main = StateGraph(MainState)
main.add_node("supervisor", supervisor)
main.add_node("math", worker)          # 子图 = 子 agent
main.add_node("finish", finish)
main.add_edge(START, "supervisor")
main.add_conditional_edges("supervisor", lambda s: s["next_agent"],
                           {"math": "math", "finish": "finish"})
main.add_edge("math", "supervisor")    # 关键：子agent干完回主管
main.add_edge("finish", END)
main = main.compile()

print(main.invoke(
    {"messages": [("user", "帮我算个数学题")], "next_agent": ""},
    {"recursion_limit": 10},
))
