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


# Provider documentation and pricing checked 2026-11-19.
CHECKED_DATE = "2026-11-19"
CHATGPT_DEFAULTS = "https://help.openai.com/en/articles/20001354-gpt-6-and-other-models-in-chatgpt"
OPENAI_PRICING = "https://developers.openai.com/api/docs/pricing"
MODELS = {
    "claude-haiku-5-5": Model(
        "Claude", 50, 250, 5, False, "low",
        "https://platform.claude.com/docs/en/models/haiku-5-5/overview",
        "Required training model", "disabled",
    ),
    "claude-sonnet-5-5": Model(
        "Claude", 1000, 5000, 50, False, "low",
        "https://platform.claude.com/docs/en/models/sonnet-5-5/overview",
        "Required training model", "between_tools",
    ),
    "claude-opus-5-5": Model(
        "Claude", 2000, 10000, 100, False, "low",
        "https://platform.claude.com/docs/en/models/opus-5-5/overview",
        "Required held-out model", "adaptive",
    ),
    "gpt-5.6-luna": Model(
        "ChatGPT", 100, 600, 10, True, "none",
        "https://developers.openai.com/api/docs/models/gpt-5.6-luna",
        "ChatGPT Free and Go default",
    ),
    "gpt-6-luna": Model(
        "ChatGPT", 50, 250, 5, True, "none",
        "https://developers.openai.com/api/docs/models/gpt-6-luna",
        "Lowest-cost adjacent GPT generation with Batch support. Free/Go text "
        "chats have no documented model fallback.",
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
LEVEL_GUIDANCE = {
    "basic": "This student writes at a basic level: short, simple sentences and everyday vocabulary.",
    "intermediate": "This student writes at an intermediate level: mostly straightforward "
                    "sentences and common vocabulary, without sophisticated phrasing.",
    "advanced": "This student writes at an advanced level: varied sentences and a good range "
                "of vocabulary, like a capable student writer.",
}
# ICNALE L2 settings. Multilingual settings have multiple candidate L1s.
ICNALE_LANGUAGES = (
    ("China", "Mandarin"), ("Indonesia", "Indonesian"), ("Japan", "Japanese"),
    ("Korea", "Korean"), ("Singapore/Malaysia", "Malay"), ("Pakistan", "Urdu"),
    ("Philippines", "Filipino"), ("Thailand", "Thai"), ("Hong Kong", "Cantonese"),
    ("Taiwan", "Mandarin"),
)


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
        if context.preceding_paragraphs:
            guidance.append("Match the vocabulary, sentence length and tone of the preceding "
                            "paragraphs, which this student wrote.")
        guidance.append("Do not add deliberate mistakes.")
        # Generated text tends to overshoot, so state a hard range inside the ±30% rule (ticket 20).
        target = request.target_length
        low, high = max(1, round(target * 0.85)), max(1, round(target * 1.15))
        return (
            f"{directions[request.prompt_style]} {' '.join(guidance)} Continue the writing below "
            f"in {low} to {high} words, and never more than {high} words. "
            "Return one paragraph of prose only. "
            "The assignment prompt and preceding paragraphs are context.\n\n"
            f"Assignment prompt:\n{assignment}\n\nPreceding paragraphs:\n{preceding}"
        )
