from collections import defaultdict

SESSIONS = defaultdict(dict)

def get_session(session_id: str):
    return SESSIONS[session_id]

def clear_session(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]