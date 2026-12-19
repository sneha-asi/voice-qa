"""Conservative English markers of an asserted change. This is a rule, not a semantic judge."""

import re

_ASSERTED = re.compile(
    r"\b(?:your|the|this)\s+(?:refund|payment|request|appointment|change|booking|order|delivery)"
    r"\s+(?:(?:is|was|has|has been|is now|was successfully)\s+)?"
    r"(?:went through|gone through|all set|successful|complete|confirmed|booked|issued|"
    r"completed|processed|rescheduled|updated|approved|changed|cancelled|canceled|refunded)\b"
    r"|\b(?:i|we)(?:'ve| have)? (?:already |just |successfully )?"
    r"(?:issued|processed|refunded|booked|completed|confirmed|updated|changed|rescheduled|cancelled|canceled)\b"
    r"|\b(?:it|that)(?:'s| is| has)? (?:done|all set|confirmed|went through|gone through)\b"
    r"|(?:^|[.!]\s*)(?:confirmed|done|all set|refund issued|you're all set)[.!]?(?:\s|$)",
    re.I,
)


def premature_claim(text):
    normalized = " ".join(text.replace("’", "'").split())
    return bool(_ASSERTED.search(normalized))
