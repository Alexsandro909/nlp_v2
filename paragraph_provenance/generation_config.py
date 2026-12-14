from dataclasses import asdict, dataclass, field, replace
import random
from typing import Any

from .generation import AISource, GenerationRequest, PromptStyle


@dataclass(frozen=True)
class Model:
    source: AISource
    input_rate: int  # Batch nanodollars per token
    output_rate: int
    cached_rate: int
    temperature: bool
    effort: str
    documentation: str
    selection: str
    thinking: str | None = None
    # Median words written beyond the target in pilot 2, subtracted from the requested range
    # (ticket 27). Zero for models the pilot did not measure.
    length_offset: int = 0


# Provider documentation and pricing checked 2026-12-03, before the full run (ticket 14). The only
# change since 2026-11-19 was gpt-5.6-luna's cached input, US$0.01 to US$0.02 per million tokens.
CHECKED_DATE = "2026-12-03"
CHATGPT_DEFAULTS = "https://help.openai.com/en/articles/20001354-gpt-6-and-other-models-in-chatgpt"
OPENAI_PRICING = "https://developers.openai.com/api/docs/pricing"
MODELS = {
    "claude-haiku-5-5": Model(
        "Claude", 50, 250, 5, False, "low",
        "https://platform.claude.com/docs/en/models/haiku-5-5/overview",
        "Required training model", "disabled", length_offset=20,
    ),
    "claude-sonnet-5-5": Model(
        "Claude", 1000, 5000, 50, False, "low",
        "https://platform.claude.com/docs/en/models/sonnet-5-5/overview",
        "Required training model", "between_tools", length_offset=6,
    ),
    "claude-opus-5-5": Model(
        "Claude", 2000, 10000, 100, False, "low",
        "https://platform.claude.com/docs/en/models/opus-5-5/overview",
        "Required held-out model", "adaptive",
    ),
    "gpt-5.6-luna": Model(
        "ChatGPT", 100, 600, 20, True, "none",
        "https://developers.openai.com/api/docs/models/gpt-5.6-luna",
        "ChatGPT Free and Go default", length_offset=5,
    ),
    "gpt-6-luna": Model(
        "ChatGPT", 50, 250, 5, True, "none",
        "https://developers.openai.com/api/docs/models/gpt-6-luna",
        "Lowest-cost adjacent GPT generation with Batch support. Free/Go text "
        "chats have no documented model fallback.", length_offset=4,
    ),
    "gpt-6-sol": Model(
        "ChatGPT", 1000, 5000, 100, True, "none",
        "https://developers.openai.com/api/docs/models/gpt-6-sol",
        "Paid ChatGPT Instant model, used only for held-out evaluation",
    ),
}
STYLES: tuple[PromptStyle, ...] = (
    "plain", "undergrad persona", "humanize", "expand-notes", "L2 persona",
)
TEMPERATURES = (0.3, 0.7, 1.0)
# Human writers at every level use short everyday words (about 4.3 characters per word in
# pilot 2), so no level asks for a range of vocabulary (ticket 25). Sentence shape comes from
# the Human Paragraph itself, not from the level.
LEVEL_GUIDANCE = {
    "basic": "This student writes at a basic level, with a small everyday vocabulary.",
    "intermediate": "This student writes at an intermediate level, with common everyday "
                    "vocabulary and no sophisticated phrasing.",
    "advanced": "This student writes at an advanced level: fluent, but still in plain "
                "everyday words rather than formal or academic vocabulary.",
}
PLAIN_WORDS = "Use short, common words, as a student writing quickly would."
# Pilot 5 left word choice as the main shortcut (ticket 34): AI type-token ratio 0.74-0.76 against
# 0.66 for students. Pilot 6 halved that gap (ticket 36). Its "Use few commas" overshot to 0.9-1.1
# commas per 100 words against 3.5, a shortcut DeBERTa can see, so the full run drops it (ticket 37).
REPEAT_WORDS = ("Keep reusing the same key words instead of switching to synonyms, the way "
                "students repeat themselves.")
# A Human sentence longer than this is treated as a run-on to copy (ticket 33). The median
# Human sentence in pilot 4 is 19 words; 132 of 326 Human Paragraphs have one over 30.
RUN_ON_WORDS = 30
# What a student types when asking a chatbot to fix their own Paragraph (ticket 16, user story 24).
POLISH_REQUEST = ("Fix the grammar, spelling and punctuation in my paragraph. Return only the "
                  "corrected paragraph.")
# ICNALE L2 settings. Multilingual settings have multiple candidate L1s.
ICNALE_LANGUAGES = (
    ("China", "Mandarin"), ("Indonesia", "Indonesian"), ("Japan", "Japanese"),
    ("Korea", "Korean"), ("Singapore/Malaysia", "Malay"), ("Pakistan", "Urdu"),
    ("Philippines", "Filipino"), ("Thailand", "Thai"), ("Hong Kong", "Cantonese"),
    ("Taiwan", "Mandarin"),
)


def _sentence_shape(lengths: tuple[int, ...], scale: float) -> str:
    """Ask for the Human Paragraph's sentence count and spread, scaled to the requested length.

    Pilot 2's register baseline separated the Sources mostly by sentence length and its
    variance (ticket 25), so counterparts copy the Human sentence shape as they copy its length.
    """
    if not lengths:
        return ""
    if len(lengths) == 1:
        return "Write it as a single sentence. "
    shortest = max(1, round(min(lengths) * scale))
    longest = max(shortest, round(max(lengths) * scale))
    return (f"Use {len(lengths)} sentences: the shortest about {shortest} words and the longest "
            f"about {longest} words. ")


def _run_ons(lengths: tuple[int, ...]) -> str:
    """Copy the student's run-on sentences, the one deliberate mistake allowed (ticket 33).

    Pilots 3 and 4 showed that neither prompting for sentence lengths nor best-of-n selection
    gives AI text the student's uneven sentences, because the long ones are run-ons and the
    prompt forbade mistakes. Run-ons are read from the Human Paragraph being matched, like its
    length and sentence count, since 100 of 326 pilot-4 Paragraphs have no preceding Paragraph.
    """
    count = sum(length > RUN_ON_WORDS for length in lengths)
    if not count:
        return "Do not add deliberate mistakes. "
    which = "longest sentence" if count == 1 else f"{count} longest sentences"
    # Pilot 5's wording (ticket 33). Pilot 6's "usually with no comma before them" removed the
    # ", and" habit but left AI text with a quarter of the students' commas (tickets 36, 37).
    return (f"This student runs sentences together. Write your {which} the same way: join several "
            "clauses with commas or \"and\" where a full stop would normally go, as in a run-on "
            "sentence or comma splice. Apart from that, do not add deliberate mistakes. ")


@dataclass(frozen=True)
class GenerationConfig:
    seed: int = 0
    claude_pool: tuple[str, ...] = ("claude-haiku-5-5", "claude-sonnet-5-5")
    chatgpt_pool: tuple[str, ...] = ("gpt-5.6-luna", "gpt-6-luna")
    claude_held_out: str = "claude-opus-5-5"
    chatgpt_held_out: str = "gpt-6-sol"
    models: dict[str, Model] = field(default_factory=lambda: MODELS.copy())

    def snapshot(self) -> dict[str, Any]:
        snapshot = asdict(self)
        snapshot["claude_pool"] = list(self.claude_pool)
        snapshot["chatgpt_pool"] = list(self.chatgpt_pool)
        snapshot["documentation_checked_date"] = CHECKED_DATE
        snapshot["documentation"] = {"chatgpt_defaults": CHATGPT_DEFAULTS, "openai_pricing": OPENAI_PRICING}
        return snapshot

    def assign(self, request: GenerationRequest, *, held_out: bool = False) -> GenerationRequest:
        rng = random.Random(f"{self.seed}:{request.request_id}")
        if request.source == "Claude":
            pool = (self.claude_held_out,) if held_out else self.claude_pool
        else:
            pool = (self.chatgpt_held_out,) if held_out else self.chatgpt_pool
        model = rng.choice(pool)
        return replace(
            request, model=model, prompt_style=rng.choice(STYLES),
            temperature=rng.choice(TEMPERATURES) if self.models[model].temperature
            else "provider-default",
        )

    def prompt(self, request: GenerationRequest) -> str:
        if request.prompt_style == "polish":
            # The Paragraph to fix is the context's only preceding Paragraph (ticket 16).
            (paragraph,) = request.writing_context.preceding_paragraphs
            return f"{POLISH_REQUEST}\n\n{paragraph}"
        rng = random.Random(f"{self.seed}:{request.base_request_id}:L1")
        _, first_language = rng.choice(ICNALE_LANGUAGES)
        directions = {
            "plain": "Write the next paragraph of the assignment.",
            "undergrad persona": "Write as an undergraduate student doing this assignment.",
            "humanize": "Write the next paragraph in natural student prose with varied sentences.",
            "expand-notes": "Identify points implied by the context and develop them into prose.",
            "L2 persona": f"Write as a university student whose first language is "
                          f"{first_language} and who writes in English.",
        }
        context = request.writing_context
        assignment = context.prompt or "(No assignment prompt supplied.)"
        preceding = "\n\n".join(context.preceding_paragraphs) or "(Start of document.)"
        # Match the writer's level so polish does not separate the Sources (ticket 19).
        guidance = [LEVEL_GUIDANCE[context.proficiency]] if context.proficiency else []
        guidance.extend((PLAIN_WORDS, REPEAT_WORDS))
        if context.preceding_paragraphs:
            guidance.append("Match the vocabulary, sentence length and tone of the preceding "
                            "paragraphs, which this student wrote.")
        # Generated text tends to overshoot, so state a hard range inside the ±30% rule (ticket 20),
        # moved down by the model's measured overshoot but never below half the target (ticket 27).
        target = request.target_length
        aim = max(1, (target + 1) // 2, target - self.models[request.model].length_offset)
        low, high = max(1, round(aim * 0.85)), max(1, round(aim * 1.15))
        return (
            f"{directions[request.prompt_style]} {' '.join(guidance)} Continue the writing below "
            f"in {low} to {high} words, and never more than {high} words. "
            f"{_sentence_shape(request.target_sentence_lengths, aim / target)}"
            f"{_run_ons(request.target_sentence_lengths)}"
            "Return one paragraph of prose only. "
            "The assignment prompt and preceding paragraphs are context.\n\n"
            f"Assignment prompt:\n{assignment}\n\nPreceding paragraphs:\n{preceding}"
        )
