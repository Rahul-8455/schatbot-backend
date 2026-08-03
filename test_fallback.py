import asyncio
import sys
from app.routers.chat import _generate_offline_fallback

def safe_print(obj):
    sys.stdout.buffer.write(str(obj).encode('utf-8'))
    sys.stdout.buffer.write(b'\n')

def test_fallback():
    user_msg = "want to apply a new machine"
    safe_print("New customer:")
    safe_print(_generate_offline_fallback(user_msg, "new"))
    safe_print("Existing customer:")
    safe_print(_generate_offline_fallback(user_msg, "existing"))

test_fallback()
