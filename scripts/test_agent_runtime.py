import asyncio

from app.providers import ModelGateway
from app.runtime import AgentEngine, RuntimeLimits
from app.runtime.state import AgentStatus


async def main():

    gateway = ModelGateway()

    engine = AgentEngine(
        gateway=gateway,
        limits=RuntimeLimits(),
    )

    try:

        state = await engine.run(
            "你是 OpsPilot。请解释在运维场景中，"
            "为什么需要结合日志、指标和链路追踪分析故障。"
        )

        print("\n========== Agent Result ==========")

        print("Task ID:", state.task_id)
        print("Status:", state.status.value)
        print("Steps:", state.step_count)
        print("Tool calls:", state.tool_call_count)

        print("Input tokens:", state.usage.input_tokens)
        print("Output tokens:", state.usage.output_tokens)
        print("Total tokens:", state.total_tokens)

        print("Duration:", state.duration_seconds)

        print("\n========== Final Answer ==========")
        print(state.final_answer)

        if state.status != AgentStatus.COMPLETED:
            print("Error:", state.error)

    finally:
        await gateway.close()


if __name__ == "__main__":
    asyncio.run(main())