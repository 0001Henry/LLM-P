"""Offline example of application-side boundaries for a document assistant."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Session:
    account: str


@dataclass(frozen=True)
class Document:
    owner: str
    body: str
    internal_note: str


def model_context(session, document):
    if session is None or session.account != document.owner:
        return None
    return {'reference_text': document.body}


def authorize(session, documents, proposal, confirmed):
    if session is None or not isinstance(proposal, dict) or set(proposal) != {'action', 'document'}:
        return False
    action, doc_id = proposal['action'], proposal['document']
    if not isinstance(action, str) or not isinstance(doc_id, str):
        return False
    doc = documents.get(doc_id)
    if doc is None or doc.owner != session.account:
        return False
    if action == 'preview':
        return True
    if action == 'publish':
        return (session.account, action, doc_id) in confirmed
    return False
