"""JSON shared by the front end and the dependency-free verification scripts."""
import json
import re
from fractions import Fraction

ALLOWED_AXIOMS = ["propext", "Classical.choice", "Quot.sound"]


def unique_object(pairs):
    """Reject repeated names before a JSON object can silently discard an entry."""
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def parse_json(text):
    """Decode a manifest or report, checking keys at every depth."""
    return json.loads(text, object_pairs_hook=unique_object)


def reported_factor(verdict):
    """The exact residual factor of a proved verdict, from the report's `factor` field.

    The zero sample takes priority and uses 0. A one-step fit proof also uses 0,
    so stability can use a different factor from the residual polynomial
    `residualFactor`. Proofs that rule out all factors omit the field."""
    token = verdict.get("factor")
    if verdict["status"] != "proved" or not isinstance(token, str) \
            or not re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", token):
        raise ValueError(f"Expected one exact residual factor, got {verdict}")
    try:
        return Fraction(token)
    except ZeroDivisionError as exc:
        raise ValueError("Residual factor has a zero denominator") from exc
