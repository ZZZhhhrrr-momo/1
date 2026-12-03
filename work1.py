import sys
from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ---------- 模型 ----------
model = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
    num_predict=1024,
)

# ---------- 子智能体的工具 ----------
@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和"""
    return a + b

# ---------- 状态 ----------
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_agent: str

# ---------- 子智能体：LLM + 工具 + 自动循环 ----------
math_agent = create_agent(
    model,
    tools=[add],
    system_prompt=(
        "你是数学专家，只负责数学计算。"
        "优先调用 add 工具完成加法，算完后直接给出最终结果，不要反问。"
    ),
    name="math_agent",
)

# ---------- 主智能体：确定性路由 ----------
def supervisor(state: State):
    if not state.get("messages"):
        return {"next_agent": "finish"}

    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage):
        return {"next_agent": "finish"}

    return {"next_agent": "math_agent"}

def finish(state: State):
    return {"next_agent": "finish"}

# ---------- 组主图 ---------
main = StateGraph(State)
main.add_node("supervisor", supervisor)
main.add_node("math_agent", math_agent)   # 编译好的智能体直接当节点
main.add_node("finish", finish)

main.add_edge(START, "supervisor")
main.add_conditional_edges(
    "supervisor",
    lambda s: s["next_agent"],
    {"math_agent": "math_agent", "finish": "finish"},
)
main.add_edge("math_agent", "supervisor")  # 回流，主从闭环
main.add_edge("finish", END)

app = main.compile()


def run_agent(question: str) -> str:
    """执行一次主从协作，并返回最后一条消息。"""

    result = app.invoke(
        {
            "messages": [("user", question)],
            "next_agent": "",
        },
        config={"recursion_limit": 20},
    )
    messages = result["messages"]
    return str(messages[-1].content) if messages else "没有生成回答。"


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or "5 加 5 等于几"
    print(run_agent(question))


if __name__ == "__main__":
    main()
