"""Parse user match input like 'Mexico vs South Africa'."""

import re
from typing import Optional, Tuple

from ingestion.team_mapping import resolve_team_name


def parse_match_input(text: str) -> Optional[Tuple[str, str]]:
    """Return (team_a, team_b) from free-text input."""
    text = text.strip()
    if not text:
        return None

    for sep in (" vs ", " v ", " VS ", " V ", "-", "–"):
        if sep.lower().strip() in text.lower():
            parts = re.split(re.escape(sep), text, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                if a and b:
                    return resolve_team_name(a), resolve_team_name(b)

    parts = text.split()
    if len(parts) >= 2:
        mid = len(parts) // 2
        return resolve_team_name(" ".join(parts[:mid])), resolve_team_name(" ".join(parts[mid:]))
    return None
