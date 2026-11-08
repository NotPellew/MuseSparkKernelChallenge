"""Initial scaffold integration: trust the producer verdict. Retained for reproducible fail-first evidence only."""
def judge(name, record):
    return record['verdict']
