"""Input processing pipeline for SIPCON chatbot.

Responsibilities:
- Clean user text safely.
- Basic profanity/safety gate.
- Language detection without breaking short button labels.
- Intent classification.
- Entity extraction.
- Add lightweight metadata for downstream routing.

Important:
- This pipeline should not decide the full workflow.
- Deterministic new-customer workflow is handled by workflow_router.py.
- Existing-customer support routing is handled by chat.py/rag_services.py.
"""

from __future__ import annotations

import re
from typing import Any, Dict

from better_profanity import profanity
from langdetect import DetectorFactory, detect

from app.agents.router import classify_intent, extract_entities

# Ensure consistent language detection.
DetectorFactory.seed = 0


SHORT_BUTTON_LABELS = {
    "not sure",
    "view specs",
    "view full specs",
    "get quote",
    "get a quote",
    "book demo",
    "book a demo",
    "compare models",
    "compare products",
    "talk to expert",
    "call support",
    "request engineer",
    "schedule calibration",
    "order spare parts",
    "amc renewal",
    "software help",
    "report issue",
    "get certificate",
    "cross-section",
    "cross section",
    "insulation thickness",
    "concentricity / ovality",
    "fibre cable",
    "fiber cable",
    "sample preparation",
    "daily qc",
    "high-volume production",
    "100% inline inspection",
    "occasional inspection",
    "manual inspection",
    "semi-automatic",
    "fully automatic",
}

WORKFLOW_BUTTON_HINTS = [
    "cable / wire",
    "springs",
    "rubber seals",
    "small precision parts",
    "cutting tools",
    "3d components",
    "electronics / pcb",
    "cross-section",
    "insulation",
    "concentricity",
    "ovality",
    "fibre",
    "fiber",
    "sample preparation",
    "coil count",
    "pitch",
    "diameter",
    "free length",
    "profile tolerance",
    "surface defect",
    "dimensional measurement",
    "magnification",
    "documentation",
    "reporting",
    "occasional inspection",
    "daily qc",
    "high-volume production",
    "inline inspection",
    "100% inline",
]

COMMERCIAL_ACTION_HINTS = [
    "quote",
    "quotation",
    "price",
    "cost",
    "demo",
    "book demo",
    "view specs",
    "specification",
    "compare",
    "talk to expert",
    "call me",
    "contact",
]

SUPPORT_ACTION_HINTS = [
    "request engineer",
    "engineer visit",
    "schedule calibration",
    "calibration",
    "certificate",
    "order spare",
    "spare parts",
    "amc",
    "warranty",
    "software help",
    "report issue",
    "complaint",
    "call support",
    "not working",
    "error",
    "issue",
    "problem",
    "machine down",
    "dongle",
    "license",
]

BUYING_HINTS = [
    "buy",
    "purchase",
    "new machine",
    "another machine",
    "which suits me",
    "suggest",
    "recommend",
    "guide me",
    "confused",
    "not sure",
    "help me choose",
    "right machine",
    "catalog",
    "catalogue",
    "show machines",
]

PRODUCT_CATEGORY_HINTS = [
    "cable",
    "wire",
    "spring",
    "rubber",
    "seal",
    "gasket",
    "fastener",
    "gear",
    "shaft",
    "cutting tool",
    "drill",
    "reamer",
    "end mill",
    "3d",
    "pcb",
    "electronics",
    "microscope",
]

NORMALIZATION_REPLACEMENTS = {
    "detalis": "details",
    "detials": "details",
    "reauirement": "requirement",
    "requirment": "requirement",
    "requrement": "requirement",
    "spair": "spare",
    "calibaration": "calibration",
    "calibraton": "calibration",
    "quation": "quotation",
    "qoute": "quote",
    "quatation": "quotation",
    "prize": "price",
    "machin": "machine",
    "machien": "machine",
    "servise": "service",
    "enginerr": "engineer",
}


class TextPipeline:
    def __init__(self):
        profanity.load_censor_words()

    # ─────────────────────────────────────────────────────────
    # Text cleaning
    # ─────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        cleaned = str(text or "")
        cleaned = cleaned.replace("\u00a0", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Do light typo normalization only on full words.
        lowered = cleaned.lower()
        for wrong, right in NORMALIZATION_REPLACEMENTS.items():
            lowered = re.sub(rf"\b{re.escape(wrong)}\b", right, lowered)

        # Preserve original capitalization only if no replacement changed.
        if lowered != cleaned.lower():
            return lowered.strip()

        return cleaned

    def _normalized_for_matching(self, text: str) -> str:
        value = str(text or "").lower()
        value = re.sub(r"[^\w\s/%.-]", " ", value, flags=re.UNICODE)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    # ─────────────────────────────────────────────────────────
    # Detection helpers
    # ─────────────────────────────────────────────────────────

    def _is_short_button_like(self, text: str) -> bool:
        clean = self._normalized_for_matching(text)
        if clean in SHORT_BUTTON_LABELS:
            return True

        if len(clean.split()) <= 4:
            return any(hint in clean for hint in WORKFLOW_BUTTON_HINTS + COMMERCIAL_ACTION_HINTS + SUPPORT_ACTION_HINTS)

        return False

    def _safe_language_detect(self, text: str) -> str:
        clean = self._normalized_for_matching(text)

        # langdetect is unreliable for short UI buttons.
        if len(clean) < 12 or self._is_short_button_like(clean):
            return "unknown"

        try:
            return detect(text)
        except Exception:
            return "unknown"

    def _detect_message_kind(self, text: str) -> str:
        clean = self._normalized_for_matching(text)

        if any(hint in clean for hint in SUPPORT_ACTION_HINTS):
            # Strong sales override.
            if any(x in clean for x in ["buy new", "new machine", "quote", "price", "demo"]):
                return "commercial_action"
            return "support_action"

        if any(hint in clean for hint in COMMERCIAL_ACTION_HINTS):
            return "commercial_action"

        if any(hint in clean for hint in WORKFLOW_BUTTON_HINTS):
            return "workflow_button"

        if any(hint in clean for hint in BUYING_HINTS):
            return "buying_guidance"

        if any(hint in clean for hint in PRODUCT_CATEGORY_HINTS):
            return "product_requirement"

        if len(clean.split()) <= 3:
            return "short_message"

        return "general"

    def _is_probably_protected_button(self, text: str) -> bool:
        """Do not profanity-block normal machine/category buttons."""
        return self._is_short_button_like(text) or self._detect_message_kind(text) in {
            "workflow_button",
            "commercial_action",
            "support_action",
        }

    def _contains_profanity(self, text: str) -> bool:
        if self._is_probably_protected_button(text):
            return False
        return profanity.contains_profanity(text)

    def _safe_classify_intent(self, text: str):
        try:
            return classify_intent(text)
        except Exception:
            class FallbackIntent:
                intent = "general_support"
                confidence = 0.0

            return FallbackIntent()

    def _safe_extract_entities(self, text: str):
        try:
            return extract_entities(text)
        except Exception:
            return extract_entities("")

    def _override_intent_if_needed(self, text: str, current_intent: str) -> str:
        kind = self._detect_message_kind(text)
        clean = self._normalized_for_matching(text)

        if kind in {"workflow_button", "buying_guidance", "product_requirement"}:
            return "machine_selection"

        if kind == "commercial_action":
            if any(x in clean for x in ["quote", "quotation", "price", "cost"]):
                return "pricing_quote"
            if "demo" in clean:
                return "demo_request"
            if "compare" in clean:
                return "model_comparison"
            if "spec" in clean:
                return "product_information"
            return "machine_selection"

        if kind == "support_action":
            if any(x in clean for x in ["calibration", "certificate"]):
                return "calibration_service"
            if any(x in clean for x in ["spare"]):
                return "spare_parts"
            if any(x in clean for x in ["amc", "warranty"]):
                return "amc_warranty"
            if any(x in clean for x in ["complaint", "report issue"]):
                return "complaint"
            if any(x in clean for x in ["software", "dongle", "license"]):
                return "software_accessories"
            return "service_issue"

        return current_intent or "general_support"

    # ─────────────────────────────────────────────────────────
    # Main public method
    # ─────────────────────────────────────────────────────────

    def process(self, text: str) -> Dict[str, Any]:
        """Run input cleaning, safety check, language detection, intent, entities."""
        original_text = text or ""
        cleaned_text = self._clean_text(original_text)

        if not cleaned_text:
            return {
                "is_safe": False,
                "error": "Empty message",
                "original_text": original_text,
                "cleaned_text": "",
                "language": "unknown",
                "intent": "unknown",
                "confidence": 0.0,
                "entities": None,
                "message_kind": "empty",
                "metadata": {},
            }

        if len(cleaned_text) > 8000:
            return {
                "is_safe": False,
                "error": "Message too long",
                "original_text": original_text,
                "cleaned_text": cleaned_text[:8000],
                "language": "unknown",
                "intent": "unknown",
                "confidence": 0.0,
                "entities": None,
                "message_kind": "too_long",
                "metadata": {"max_length": 8000},
            }

        # Profanity filter.
        if self._contains_profanity(cleaned_text):
            return {
                "is_safe": False,
                "error": "Profanity detected",
                "original_text": original_text,
                "cleaned_text": cleaned_text,
                "language": "unknown",
                "intent": "unsafe",
                "confidence": 1.0,
                "entities": None,
                "message_kind": "unsafe",
                "metadata": {},
            }

        language = self._safe_language_detect(cleaned_text)
        message_kind = self._detect_message_kind(cleaned_text)

        intent_data = self._safe_classify_intent(cleaned_text)
        entities = self._safe_extract_entities(cleaned_text)

        final_intent = self._override_intent_if_needed(
            cleaned_text,
            getattr(intent_data, "intent", "general_support"),
        )

        confidence = float(getattr(intent_data, "confidence", 0.0) or 0.0)

        # For deterministic button/category overrides, confidence should be high
        # enough so downstream routing does not treat it as fallback/noise.
        if final_intent != getattr(intent_data, "intent", None):
            confidence = max(confidence, 0.92)

        return {
            "is_safe": True,
            "language": language,
            "intent": final_intent,
            "confidence": confidence,
            "entities": entities,
            "original_text": original_text,
            "cleaned_text": cleaned_text,
            "message_kind": message_kind,
            "metadata": {
                "is_short_button_like": self._is_short_button_like(cleaned_text),
                "normalized_text": self._normalized_for_matching(cleaned_text),
                "raw_intent": getattr(intent_data, "intent", None),
                "raw_confidence": getattr(intent_data, "confidence", None),
            },
        }


text_pipeline = TextPipeline()