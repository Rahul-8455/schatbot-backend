import asyncio
import re

async def main():
    user_msg = "show me all new machines"
    query_lower = user_msg.lower()
    catalog_pattern = re.compile(
        r"\b(all\s*machines?|all\s*new\s*machines?|list\s*machines?|show\s*all|every\s*machine|catalog(ue)?|portfolio|products?|what\s*machines?)\b",
        re.IGNORECASE
    )
    is_catalog = bool(catalog_pattern.search(query_lower)) and not any(w in query_lower for w in ["price", "cost", "quote"])
    print("show me all new machines is catalog:", is_catalog)

    from app.services.llm_service import chat_completion_stream
    print("\nTesting chat_completion_stream fallback...")
    res = chat_completion_stream([{"role": "user", "content": "i want to buy a new machines"}])
    for chunk in res:
        print(chunk, end="")
    print("\nDone")

asyncio.run(main())
