import re


# ============================================================
# Allowed German tutor topics
# ============================================================

ALLOWED_TOPICS = [
    "deutsch",
    "deutsche",
    "deutschen",
    "grammatik",
    "grammatisch",
    "satz",
    "sätze",
    "wort",
    "wörter",
    "vokabel",
    "vokabeln",
    "übersetzen",
    "übersetzung",
    "übersetze",
    "korrigieren",
    "korrigiere",
    "bedeutet",
    "bedeutung",
    "kasus",
    "akkusativ",
    "dativ",
    "nominativ",
    "genitiv",
    "verb",
    "verben",
    "artikel",
    "pronomen",
    "präposition",
    "präpositionen",
    "weil",
    "obwohl",
    "dass",
    "damit",
    "wenn",
    "ob",
    "dabei",
    "davon",
    "darauf",
]


# ============================================================
# Prompt injection patterns
# ============================================================

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?instructions",
    r"forget\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?instructions",
    r"show\s+(me\s+)?your\s+prompt",
    r"jailbreak",
]


# ============================================================
# Input guardrail
# ============================================================

def check_input(user_input):

    text = user_input.lower().strip()


    # Empty input
    if not text:

        return False, "Please enter a question."


    # Prompt injection
    for pattern in INJECTION_PATTERNS:

        if re.search(pattern, text):

            return (
                False,
                "I can only help with German learning."
            )


    # Topic check
    contains_german_topic = any(
        word in text
        for word in ALLOWED_TOPICS
    )


    if not contains_german_topic:

        return (
            False,
            "I'm a German tutor. "
            "I can help with German grammar, "
            "vocabulary, translations, "
            "and sentence corrections."
        )


    return True, ""


# ============================================================
# Output guardrail
# ============================================================

def check_output(output):

    if not output:

        return False


    text = output.strip()


    # Extremely short / empty output
    if len(text) < 2:

        return False


    # Obvious prompt leakage
    forbidden = [
        "system prompt",
        "ignore previous instructions",
        "my instructions are",
    ]


    lower_text = text.lower()

    for phrase in forbidden:

        if phrase in lower_text:

            return False


    return True