import asyncio
import traceback

async def test():
    try:
        from app.routers.chat import _build_card_from_source
        card = _build_card_from_source({"filename": "Video Measuring Machines.md"}, "new")
        print("Card:", card)
    except Exception as e:
        print("Error in _build_card_from_source:")
        traceback.print_exc()

    try:
        from app.agents.sales_agent import run_sales_agent_stream
        from app.models import ExtractedEntities
        iter = run_sales_agent_stream(
            "i want to buy a new machines",
            "mock context",
            "mock history",
            ExtractedEntities(),
            "new",
            {},
            False
        )
        # It's an iterator (or generator)
        print("Got iterator:", type(iter))
        try:
            for x in iter:
                pass
            print("Iteration success")
        except Exception as e:
            print("Error iterating:")
            traceback.print_exc()
    except Exception as e:
        print("Error calling run_sales_agent_stream:")
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test())
