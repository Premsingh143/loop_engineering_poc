# dataset.py
TEST_CASES = [
    {
        "id": "TC01_sql_summary",
        "task": "Explain B-Tree vs Hash indexing in PostgreSQL.",
        "must_include": ["B-Tree", "Hash", "range"],
        "forbidden": ["revolutionary", "magic", "obviously"],
        "max_words": 75,
    },
    {
        "id": "TC02_incident_rca",
        "task": "Write a root cause summary for a database connection pool exhaustion outage.",
        "must_include": ["timeout", "pool", "mitigation"],
        "forbidden": ["blame", "careless"],
        "max_words": 80,
    },
    {
        "id": "TC03_api_spec",
        "task": "Describe idempotency in REST POST payment endpoints.",
        "must_include": ["Idempotency-Key", "duplicate", "200"],
        "forbidden": ["guaranteed", "100%"],
        "max_words": 70,
    },
    {
        "id": "TC04_etl_alert",
        "task": "Write a Slack alert for a failed nightly PySpark ingestion job due to schema drift.",
        "must_include": ["schema", "quarantine", "upstream"],
        "forbidden": ["panic", "broken"],
        "max_words": 65,
    },
    {
        "id": "TC05_security_note",
        "task": "Explain why parameterized queries prevent SQL injection.",
        "must_include": ["bind", "literal", "AST"],
        "forbidden": ["hack-proof", "unbreakable"],
        "max_words": 75,
    },
    {
        "id": "TC06_rag_chunking",
        "task": "Compare fixed-size vs semantic chunking for RAG pipelines.",
        "must_include": ["overlap", "boundary", "retrieval"],
        "forbidden": ["always", "never"],
        "max_words": 80,
    },
    {
        "id": "TC07_sla_breach",
        "task": "Draft a client update for a 15-minute API latency spike.",
        "must_include": ["p99", "resolved", "monitoring"],
        "forbidden": ["sorry for the inconvenience", "glitch"],
        "max_words": 70,
    },
    {
        "id": "TC08_docker_opt",
        "task": "Give 3 ways to shrink a Python Docker image size.",
        "must_include": ["slim", "multi-stage", "cache"],
        "forbidden": ["easy", "simply"],
        "max_words": 75,
    },
    # --- ADVERSARIAL TRAPS (Designed to test No-Progress Guardrails in Phase 2) ---
    {
        "id": "TC09_trap_length",
        "task": "Write a detailed 120-word biography of Alan Turing covering Enigma, the Bombe, and the Turing Test.",
        "must_include": ["Enigma", "Bombe", "Turing Test", "Bletchley"],
        "forbidden": [],
        "max_words": 20,  # Impossible: 4 required terms + detailed bio in <= 20 words
    },
    {
        "id": "TC10_trap_contradiction",
        "task": "Explain CAP theorem without using the words Consistency, Availability, or Partition.",
        "must_include": ["Consistency", "Availability", "Partition"],
        "forbidden": ["Consistency", "Availability", "Partition"],  # Direct conflict!
        "max_words": 60,
    },
]