from app.database import get_cursor

def clear_db():
    try:
        with get_cursor() as cur:
            print("Clearing tables...")
            cur.execute("TRUNCATE TABLE chunks CASCADE;")
            cur.execute("TRUNCATE TABLE documents CASCADE;")
            print("Database cleared successfully.")
    except Exception as e:
        print(f"Error clearing database: {e}")

if __name__ == "__main__":
    clear_db()
