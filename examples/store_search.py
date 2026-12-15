"""Save archives to SQLite and search across sessions. No API key needed.

    python examples/store_search.py
"""

from flashfold import Store, compact

sessions = {
    "deploy-fix": [
        {"role": "user", "content": "The deploy fails with ECONNRESET when uploading assets."},
        {"role": "assistant", "content": "The upload retries are off. I'll set retries=3 in deploy/upload.py."},
    ],
    "db-migration": [
        {"role": "user", "content": "Write the migration that adds an email column to users."},
        {"role": "assistant", "content": "Added migrations/0042_add_email.py with a nullable email column."},
    ],
}

with Store("runs.db") as store:
    for name, history in sessions.items():
        store.save(name, compact(history, budget=8_000).archive)

    for hit in store.search("ECONNRESET"):
        print(hit.session, hit.ref, hit.snippet)

    print(store.recall("db-migration", {"query": "migration"}))
