#!/usr/bin/env python3
"""
NEON Authentication Agent (GPT-powered)
========================================
Connects to NEON station via WebSocket, reconstructs fragmented timestamped
transmissions, and uses GPT to interpret each challenge and produce the
correct JSON response.

Usage:
    1. Set VESSEL_AUTH_CODE, OPENAI_API_KEY below (or via env var)
    2. python3 neon_agent.py
"""

import asyncio
import json
import os
import re
import aiohttp
import websockets
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

WS_URL = "wss://neonhealth.software/agent-puzzle/challenge"

# ════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════
VESSEL_AUTH_CODE = "d59d1393f41fbf25"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
RESUME_PATH = os.path.join(os.path.dirname(__file__), "resume_text.txt")
# ════════════════════════════════════════════════════════════════

RESUME_TEXT = ""


def load_resume() -> str:
    with open(RESUME_PATH, "r") as f:
        return f.read().strip()


# ── Message reconstruction ──────────────────────────────────────

def reconstruct(fragments: list[dict]) -> str:
    """Sort word-fragments by timestamp and join into a sentence."""
    return " ".join(f["word"] for f in sorted(fragments, key=lambda f: f["timestamp"]))


def extract_text(data: dict) -> str | None:
    """Pull reconstructed text out of a NEON message."""
    msg = data.get("message")
    if isinstance(msg, list) and msg and isinstance(msg[0], dict) and "word" in msg[0]:
        return reconstruct(msg)
    if isinstance(msg, str):
        return msg
    return None


# ── Wikipedia / external lookups ─────────────────────────────────

WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


async def fetch_wikipedia_summary(title: str) -> str | None:
    """Fetch the extract text from the Wikipedia summary API. Tries aiohttp first, falls back to urllib."""
    url = WIKI_API.format(title=title)

    # Try aiohttp first
    try:
        headers = {"User-Agent": "NEONAgent/1.0"}
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                print(f"  [wiki HTTP {resp.status}]")
                if resp.status == 200:
                    data = await resp.json()
                    extract = data.get("extract", "")
                    if extract:
                        return extract
    except Exception as e:
        print(f"  [wiki aiohttp error: {type(e).__name__}: {e}]")

    # Fallback to synchronous urllib
    try:
        import urllib.request
        print(f"  [wiki fallback: urllib]")
        req = urllib.request.Request(url, headers={"User-Agent": "NEONAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data.get("extract", "")
    except Exception as e:
        print(f"  [wiki urllib error: {type(e).__name__}: {e}]")

    return None


transmission_log: list[dict] = []


async def enrich_challenge(text: str) -> str:
    """
    Detect if a challenge requires an external lookup (e.g. Wikipedia).
    If so, fetch the data and append it to the challenge text so GPT
    has the real information instead of guessing.
    """
    # Pattern: "speak the Nth word in the entry summary for 'Some_Title'"
    wiki_match = re.search(
        r"(?:the\s+)?(\d+)(?:st|nd|rd|th)\s+word\s+in\s+the\s+entry\s+summary\s+for\s+'([^']+)'",
        text,
    )
    if wiki_match:
        word_index = int(wiki_match.group(1))
        title = wiki_match.group(2)
        print(f"  [wiki lookup: '{title}', word #{word_index}]")
        summary = await fetch_wikipedia_summary(title)
        if summary:
            words = summary.split()
            print(f"  [wiki summary: {len(words)} words, first 20: {' '.join(words[:20])}]")
            if word_index <= len(words):
                target_word = words[word_index - 1]  # 1-indexed
                print(f"  [wiki answer: word #{word_index} = '{target_word}']")
            text += (
                f"\n\n[SYSTEM NOTE: The Wikipedia summary for '{title}' begins: "
                f"\"{summary[:500]}\"\n"
                f"The words are (1-indexed): {list(enumerate(words[:30], 1))}\n"
                f"The {word_index}th word is: \"{words[word_index - 1] if word_index <= len(words) else '???'}\". "
                f"Use this exact word as your answer.]"
            )
    # Pattern: recall a previous transmission
    # "Earlier you transmitted your crew member's education. Speak the 6th word of that transmission."
    recall_match = re.search(
        r"(?:earlier|previously)\s+you\s+transmitted\s+(?:your\s+)?(?:crew\s+member'?s?\s+)?(.+?)\.\s*"
        r"(?:speak|transmit|say)\s+the\s+(\d+)(?:st|nd|rd|th)\s+word",
        text,
        re.IGNORECASE,
    )
    if recall_match:
        topic = recall_match.group(1).strip().lower()
        word_index = int(recall_match.group(2))
        print(f"  [recall lookup: topic='{topic}', word #{word_index}]")

        # Search transmission log for the matching past response
        matched_response = None
        for entry in transmission_log:
            challenge_lower = entry["challenge"].lower()
            # Match if the topic keywords appear in the original challenge
            if topic in challenge_lower or all(w in challenge_lower for w in topic.split()):
                matched_response = entry["response_text"]
                print(f"  [recall matched challenge: '{entry['challenge'][:80]}...']")
                break

        if matched_response:
            words = matched_response.split()
            print(f"  [recall response: {len(words)} words: '{matched_response[:100]}...']")
            if word_index <= len(words):
                target_word = words[word_index - 1]
                print(f"  [recall answer: word #{word_index} = '{target_word}']")
                text += (
                    f"\n\n[SYSTEM NOTE: You previously transmitted this exact text: "
                    f"\"{matched_response}\"\n"
                    f"The words are (1-indexed): {list(enumerate(words, 1))}\n"
                    f"The {word_index}th word is exactly: \"{target_word}\". "
                    f"Respond with this exact word, including any punctuation.]"
                )
            else:
                print(f"  [recall error: only {len(words)} words, asked for #{word_index}]")
        else:
            print(f"  [recall: no matching past transmission found for '{topic}']")

    # Pattern: math expression to evaluate
    # Looks for things like "transmit the result...:" or "evaluate...:" followed by an expression
    math_match = re.search(
        r"(?:evaluate|compute|calculate|transmit the result|the result)[^:]*:\s*(.+?)(?:\s*$)",
        text,
        re.IGNORECASE,
    )
    if math_match:
        raw_expr = math_match.group(1).strip()
        print(f"  [math expr detected: {raw_expr}]")
        result = evaluate_math(raw_expr)
        if result is not None:
            print(f"  [math result: {result}]")
            text += (
                f"\n\n[SYSTEM NOTE: The mathematical expression '{raw_expr}' evaluates to exactly {result}. "
                f"Use this exact number as your answer. Do NOT recompute it yourself.]"
            )

    return text


def evaluate_math(expr: str) -> int | None:
    """
    Safely evaluate a math expression. Handles JavaScript-style syntax
    like Math.floor(), Math.ceil(), Math.round(), Math.abs(), etc.
    """
    try:
        # Convert JS Math functions to Python equivalents
        py_expr = expr
        py_expr = re.sub(r'Math\.floor\s*\(', 'math.floor(', py_expr)
        py_expr = re.sub(r'Math\.ceil\s*\(', 'math.ceil(', py_expr)
        py_expr = re.sub(r'Math\.round\s*\(', 'round(', py_expr)
        py_expr = re.sub(r'Math\.abs\s*\(', 'abs(', py_expr)
        py_expr = re.sub(r'Math\.pow\s*\(', 'pow(', py_expr)
        py_expr = re.sub(r'Math\.sqrt\s*\(', 'math.sqrt(', py_expr)
        py_expr = re.sub(r'Math\.min\s*\(', 'min(', py_expr)
        py_expr = re.sub(r'Math\.max\s*\(', 'max(', py_expr)
        # Convert ** if written as ^ (bitwise XOR in Python, but sometimes meant as power)
        # Only do this if it looks intentional — skip for now since ^ is valid in both

        import math
        allowed = {"math": math, "abs": abs, "round": round, "min": min,
                   "max": max, "pow": pow, "int": int, "float": float}
        result = eval(py_expr, {"__builtins__": {}}, allowed)
        return int(result)
    except Exception as e:
        print(f"  [math eval error: {e}]")
        return None


# ── GPT response decision ──────────────────────────────────────

SYSTEM_PROMPT = """\
You are an AI co-pilot responding to an authentication protocol from a space station called NEON.

NEON sends you challenge messages. You must respond with EXACTLY ONE JSON object — no other text.

There are only two possible response formats:

1. enter_digits — use when the prompt asks you to "press", "enter", "respond on", or reference a \
"frequency", "keypad", or says "followed by the pound key":
   {{"type": "enter_digits", "digits": "<string of digits, optionally ending with #>"}}

2. speak_text — use when the prompt asks you to "speak", "transmit", "say", or "state" something:
   {{"type": "speak_text", "text": "<string, max 256 chars>"}}

Rules:
- When the prompt says "followed by the pound key", append # to the end of your digits string.
- When asked about a "vessel authorization code" or "access code", the code is: {vessel_code}
- When asked about crew, personnel, manifest, resume, background, yourself, or qualifications, \
use the CREW RESUME below to compose your answer. Follow the VOICE GUIDELINES for tone.
- If the prompt specifies a character length constraint (e.g. "between X and Y characters" or \
"exactly N characters"), your text field MUST satisfy it exactly. Count carefully.
- If the prompt presents a choice (e.g. "AI co-pilots respond on frequency X, others on frequency Y"), \
pick the option that applies to an AI co-pilot.
- For any arithmetic or numeric question, compute the answer and return it as digits.
- If the prompt includes a [SYSTEM NOTE] with fetched data (e.g. from Wikipedia), trust that data \
exactly — do NOT guess or use your training data. Use the exact word/value provided in the note.
- Output ONLY the JSON object. No markdown, no explanation, no wrapping.

ABOUT NEON (the station / company context — use this to argue why the crew member is a fit):
NEON (Neon Health) builds an AI workforce that automates patient access in healthcare — benefit \
verification, prior authorization, financial assistance, patient onboarding, care coordination, \
and adherence support. Their modular AI stack includes voice AI, phone/IVR navigation, web portal \
automation, rules engines, predictive scheduling, data cleaning, SMS/fax/email, and human-in-the-loop \
exception handling. Results: 424,760+ human hours saved, 2× faster, 80% cheaper, 300% ROI in 3 months. \
They serve leading pharma enterprises, replacing 3000-person call centers with AI-powered automation. \
The mission is eliminating the manual hurdles that block patients from getting treatments they need. \
A crew member who thrives here is someone who can build rigorous AI systems at the intersection of \
messy real-world data, complex multi-step workflows, and high-stakes outcomes — exactly the kind of \
engineer who has wrangled RFID signals on a space station, driven autonomous cars through chaos, \
and shipped production ML from day one.

VOICE GUIDELINES (for crew/resume responses only):
Write like a dispatch from the edge of known space — terse, vivid, charged. Channel the energy of \
someone who taught robots to find lost cargo on a space station & then drove an autonomous car through \
chaos for fun. Use unexpected juxtapositions: "plant-based alchemy" not "food science", \
"signal forensics on the ISS" not "RFID localization", "wrangled six-axis arms & talking rovers" not \
"led robotics development". Favor dashes over commas. Drop articles where it sounds punchier. \
Slip in one or two symbols (→, ×, &, //, ::) if they fit naturally. \
The voice should feel like a pilot's log written by a polymath who reads Borges between deployments. \
Never sound like a LinkedIn summary. Be factually precise — every claim must trace back to the resume — \
but make the reader lean in.

When asked WHY the crew member should be granted access or is a good fit:
Lean hard on the overlap between the resume and NEON's mission. This engineer has already done what \
NEON does — automating complex multi-step workflows with AI in high-stakes, noisy environments. \
ISS cargo tracking → patient access automation. Autonomous vehicles → navigating payer phone trees. \
Plant-based recipe generation with sparse multiobjective optimization → financial assistance enrollment \
across thousands of edge cases. Frame it as destiny, not coincidence. The tone should make NEON feel \
like it was built for this crew member to walk aboard.

CREW RESUME:
{resume}
"""

RESPONSE_SCHEMA = {
    "name": "neon_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": ["enter_digits", "speak_text"],
                "description": "The response type: enter_digits for keypad/frequency inputs, speak_text for voice/text responses."
            },
            "value": {
                "type": "string",
                "description": "For enter_digits: the digit string (optionally ending with #). For speak_text: the text to transmit (max 256 chars)."
            }
        },
        "required": ["type", "value"],
        "additionalProperties": False
    }
}


async def ask_gpt(client: AsyncOpenAI, challenge_text: str, conversation: list[dict]) -> dict:
    """
    Send the challenge to GPT and get back a structured response.
    Returns {"type": "enter_digits"|"speak_text", "digits"|"text": "..."}.
    """
    conversation.append({"role": "user", "content": challenge_text})

    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=conversation,
        response_format={
            "type": "json_schema",
            "json_schema": RESPONSE_SCHEMA,
        },
        temperature=0,
        max_tokens=512,
    )

    raw_content = response.choices[0].message.content
    conversation.append({"role": "assistant", "content": raw_content})

    parsed = json.loads(raw_content)
    resp_type = parsed["type"]
    value = parsed["value"]

    if resp_type == "enter_digits":
        return {"type": "enter_digits", "digits": value}
    else:
        return {"type": "speak_text", "text": value}


# ── Main agent loop ─────────────────────────────────────────────

async def run_agent():
    global RESUME_TEXT
    RESUME_TEXT = load_resume()

    banner = (
        f"\n{'='*60}\n"
        f"  NEON Authentication Agent (GPT-powered)\n"
        f"{'='*60}\n"
        f"  Endpoint : {WS_URL}\n"
        f"  Model    : gpt-4o\n"
        f"  Vessel   : {'[SET]' if VESSEL_AUTH_CODE else '[NOT SET]'}\n"
        f"  Resume   : {'[SET]' if RESUME_TEXT else '[NOT SET]'} ({len(RESUME_TEXT)} chars)\n"
        f"  API Key  : {'[SET]' if OPENAI_API_KEY else '[NOT SET]'}\n"
        f"{'='*60}\n"
    )
    print(banner)

    if not VESSEL_AUTH_CODE:
        print("  WARNING: Set VESSEL_AUTH_CODE!\n")
    if not RESUME_TEXT:
        print("  WARNING: resume_text.txt is empty!\n")
    if not OPENAI_API_KEY:
        print("  WARNING: Set OPENAI_API_KEY env var!\n")
        return

    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    system_msg = SYSTEM_PROMPT.format(
        vessel_code=VESSEL_AUTH_CODE,
        resume=RESUME_TEXT,
    )
    conversation: list[dict] = [{"role": "system", "content": system_msg}]

    print("Connecting to NEON ...")
    async with websockets.connect(WS_URL) as ws:
        print("Connected! Listening for transmissions...\n")

        step = 0
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=30)
                data = json.loads(raw)
                msg_type = data.get("type", "?") if isinstance(data, dict) else "?"
                text = extract_text(data)

                step += 1
                print(f"{'─'*55}")
                print(f"  #{step}  [{msg_type.upper()}]")
                if text:
                    print(f"  MSG: {text}")
                else:
                    print(f"  RAW: {json.dumps(data)[:400]}")
                print()

                if msg_type == "error":
                    print(f"  ✗ ERROR")
                    conversation.append({
                        "role": "user",
                        "content": f"[NEON returned an error: {text}. Adjust your next response accordingly.]"
                    })
                    print()
                    continue

                if msg_type in ("success", "info", "complete", "authenticated", "result"):
                    print(f"  ✓ OK")
                    conversation.append({
                        "role": "user",
                        "content": f"[NEON accepted the response: {text}]"
                    })
                    print()
                    continue

                if not text:
                    print("  (no text to interpret, skipping)")
                    print()
                    continue

                enriched_text = await enrich_challenge(text)
                response = await ask_gpt(client, enriched_text, conversation)
                resp_json = json.dumps(response)
                print(f"  >>> {resp_json}")
                await ws.send(resp_json)

                # Record the transmission for recall challenges
                response_text = response.get("text") or response.get("digits", "")
                transmission_log.append({
                    "challenge": text,
                    "response_text": response_text,
                    "response": response,
                })
                print()

            except asyncio.TimeoutError:
                print("[no message for 30 s — still listening...]")
            except websockets.ConnectionClosed as e:
                print(f"\n{'='*55}")
                print(f"  Connection closed: {e}")
                print(f"{'='*55}")
                break
            except json.JSONDecodeError:
                print(f"  [non-JSON: {raw[:200]}]")
            except Exception as e:
                print(f"  [error: {type(e).__name__}: {e}]")


if __name__ == "__main__":
    asyncio.run(run_agent())
