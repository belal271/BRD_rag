import os
import sys
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# 1. Load environment variables
load_dotenv()

# 2. Get the connection string
db_url = os.getenv("DB_CONNECTION_STRING")

print("--- Database Connection Verification ---")

if not db_url:
    print("❌ Error: DB_CONNECTION_STRING not found in .env file.")
    sys.exit(1)

# Mask the password for security when printing
masked_url = db_url.split("@")[1] if "@" in db_url else "..."
print(f"Attempting to connect to: ...@{masked_url}")

try:
    # 3. Create the SQLAlchemy Engine
    engine = create_engine(db_url)

    # 4. Test the connection and check for the vector extension
    with engine.connect() as connection:
        print("✅ Connection successful!")
        
        # Run a query to check if pgvector is enabled
        result = connection.execute(text("SELECT * FROM pg_extension WHERE extname = 'vector'"))
        row = result.fetchone()
        
        if row:
            print("✅ 'vector' extension is ENABLED. You are ready to go!")
        else:
            print("⚠️  Connection worked, BUT 'vector' extension is MISSING.")
            print("   Please run 'CREATE EXTENSION vector;' in your Supabase SQL Editor.")

except Exception as e:
    print("\n❌ Connection Failed!")
    print(f"Error details: {e}")
    print("\nTroubleshooting Tips:")
    print("1. Check if your password contains special characters like # or @. If so, they might need URL encoding.")
    print("2. Ensure your IP is allowed (or you are using the Supabase 'Transaction' pooler port 6543 or 'Session' port 5432).")
    print("3. Verify the database hostname in the string.")