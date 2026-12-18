"""Turns the Comprehensive Rules .txt file into a list of rule dicts."""

import re
import urllib.request

# "100.1. text", "100.1a text" and "702.19b text" style lines
RULE_LINE = re.compile(r"^(\d{3}\.\d+[a-z]?)\.?\s+(.+)$")
# "100. General" style section headings (the 3 digit ones)
SECTION_LINE = re.compile(r"^(\d{3})\.\s+(.+)$")
# "7. Additional Rules" style chapter headings (single digit)
CHAPTER_LINE = re.compile(r"^\d\.\s+\S")


def read_rules_text(source):
    """Read the rules file from a local path or an http(s) URL and return it as a string."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=30) as response:
            raw_bytes = response.read()
    else:
        with open(source, "rb") as rules_file:
            raw_bytes = rules_file.read()
    return decode_rules_bytes(raw_bytes)


def decode_rules_bytes(raw_bytes):
    """Decode the file bytes. utf-8-sig strips the BOM the official file starts with."""
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        # some older versions of the file were saved as Windows-1252
        return raw_bytes.decode("cp1252")


def parse_rules(text):
    """Parse the rules text into a list of {"rule_number", "section", "text"} dicts."""
    rules = []
    current_section = ""

    # splitlines() handles both \n and the \r\n Windows line endings
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line:
            continue

        # The Glossary comes after the last rule. The word also shows up in the
        # table of contents at the top, so only stop once we've seen real rules.
        if line == "Glossary" and rules:
            break

        rule_match = RULE_LINE.match(line)
        if rule_match:
            rules.append({
                "rule_number": rule_match.group(1),
                "section": current_section,
                "text": rule_match.group(2).strip(),
            })
            continue

        section_match = SECTION_LINE.match(line)
        if section_match:
            current_section = f"{section_match.group(1)}. {section_match.group(2).strip()}"
            continue

        # Chapter headings aren't rules, and they shouldn't get glued onto the last rule either
        if CHAPTER_LINE.match(line):
            continue

        # Anything else after a rule is usually an "Example:" line, so keep it with that rule
        if rules:
            rules[-1]["text"] += " " + line

    return rules
