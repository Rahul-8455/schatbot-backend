# save as check.py, run: python check.py
import sys
sys.path.insert(0, ".")

print("=== 1. Config ===")
from app.config import get_settings
s = get_settings()
print(f"OpenAI Key: {'SET ✅' if s.openai_api_key else 'MISSING 🔴'}")
print(f"Model: {s.openai_chat_model}")
print(f"top_k: {s.top_k}")

print("\n=== 2. DB Chunks ===")
from app.services.vector_store import _current_db_chunk_count
print(f"Chunks in DB: {_current_db_chunk_count()}")

print("\n=== 3. Retrieval Test ===")
from app.services.vector_store import get_raw_results_for_query, get_context_for_query
rows = get_raw_results_for_query("what machines do you offer", 5)
print(f"Raw results: {len(rows)}")
for r in rows:
    print(f"  score={r.get('score',0):.3f} | {r.get('filename')}")

chunks, _ = get_context_for_query("what machines do you offer")
print(f"Context chunks after threshold: {len(chunks)}")

print("\n=== 4. System Prompt Test ===")
from app.services.llm_service import build_system_prompt
sp = build_system_prompt("new", context_chunks=["test chunk"], message="test")
print(f"Length: {len(sp)}")
print(f"Has MAIN_PROMPT (SIPCON): {'✅' if 'SIPCON' in sp else '🔴 MISSING'}")
print(f"Has KB CONTEXT: {'✅' if 'KB CONTEXT' in sp else '🔴 MISSING'}")
print(f"Has KB RULE: {'✅' if 'KNOWLEDGE BASE ENFORCEMENT' in sp else '🔴 MISSING'}")

print("\n=== 5. Live LLM Test ===")
from app.services.llm_service import chat_completion
resp = chat_completion(
    messages=[{"role": "user", "content": "what machines do you offer"}],
    customer_type="new",
    context_chunks=chunks if chunks else ["SIPCON makes precision measuring machines"]
)
print(f"Response: {resp[:300]}")