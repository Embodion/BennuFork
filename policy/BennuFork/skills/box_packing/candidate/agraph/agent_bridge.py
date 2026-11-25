from __future__ import annotations

from .mailbox import Mailbox, SemanticUnavailable


def check_schema(answer, schema):
    """Minimal structural check: dict with the schema's required top-level keys."""
    if not isinstance(answer, dict):
        raise SemanticUnavailable('semantic answer is not a JSON object')
    missing = [k for k in (schema or {}).get('required', []) if k not in answer]
    if missing:
        raise SemanticUnavailable(f'semantic answer missing keys {missing}')
    return answer


class MailboxAgent:
    def __init__(self, mailbox: Mailbox, timeout=900., poll=.5, context=None, log=None):
        self.mailbox, self.timeout, self.poll = mailbox, float(timeout), float(poll)
        self.context = dict(context or {})
        self.seq = 0
        self.calls = []
        self.log = log or (lambda event, **kw: None)

    def ask(self, purpose, prompt, images=(), schema=None):
        if not __import__('os').environ.get('RSI_SEMANTIC_MAILBOX'):
            raise SemanticUnavailable('semantic service not running (no API credentials)')
        self.timeout = min(self.timeout, 250.)
        self.seq += 1
        rid = self.mailbox.submit(self.seq, purpose, prompt, images=[p for p in images if p],
                                  schema=schema, context=self.context)
        self.log('semantic_request', seq=self.seq, request_id=rid, purpose=purpose)
        response = self.mailbox.wait(rid, self.timeout, self.poll)
        receipt = response.get('receipt', {})
        self.calls.append(dict(seq=self.seq, request_id=rid, purpose=purpose,
                               returned_models=receipt.get('returned_models'),
                               cost_usd=receipt.get('cost_usd')))
        self.log('semantic_response', seq=self.seq, request_id=rid, purpose=purpose,
                 returned_models=receipt.get('returned_models'))
        return check_schema(response['answer'], schema)
