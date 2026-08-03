"""Intent router and entity extraction for SIPCON chatbot.

This router is intentionally deterministic and lightweight.

Important architecture:
- text_pipeline.py cleans input and may override obvious button/action intents.
- workflow_router.py controls the strict new-customer workflow.
- This file only provides a stable initial intent and extracted entities.
"""

from __future__ import annotations

import re
from typing import Iterable

from app.models import ExtractedEntities, IntentClassification


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    value = str(text or "").lower()
    value = value.replace("\u00a0", " ")
    value = re.sub(r"[^\w\s/%+.-]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _contains_any(text: str, keywords: Iterable[str]) -> bool:
    normalized = _normalize(text)
    return any(str(keyword).lower() in normalized for keyword in keywords)


def _matches_phrase(text: str, keywords: Iterable[str]) -> bool:
    normalized = _normalize(text)

    for keyword in keywords:
        clean_keyword = _normalize(keyword)
        if not clean_keyword:
            continue

        # Exact phrase/word-boundary style match.
        if re.search(r"(?<!\w)" + re.escape(clean_keyword) + r"(?!\w)", normalized):
            return True

    return False


def _is_exact_or_short_greeting(text: str) -> bool:
    normalized = _normalize(text)

    if normalized in {
        "hello",
        "hi",
        "hii",
        "hiii",
        "hey",
        "heyy",
        "hlo",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "greetings",
    }:
        return True

    return False


def _has_question_word(text: str) -> bool:
    normalized = _normalize(text)
    return any(
        phrase in normalized
        for phrase in [
            "what",
            "how",
            "when",
            "where",
            "why",
            "who",
            "which",
            "tell me",
            "explain",
            "describe",
            "details",
            "detail",
        ]
    )


# ---------------------------------------------------------------------------
# Keyword groups
# ---------------------------------------------------------------------------

_GUIDED_SELECTION_KEYWORDS = [
    "i am confused",
    "confused",
    "guide me",
    "please guide me",
    "help me choose",
    "help me select",
    "which suits me",
    "which machine suits me",
    "which machine is suitable",
    "which machine is better",
    "which one is better",
    "which one should i buy",
    "which machine should i buy",
    "suggest me",
    "suggest according to my requirement",
    "recommend machine",
    "recommend a machine",
    "best machine for me",
    "according to my requirement",
    "as per my requirement",
    "not sure",
    "i don't know",
    "i dont know",
    "right machine",
    "suitable machine",
    "what should i buy",
]

_BUYING_KEYWORDS = [
    "buy machine",
    "buy a machine",
    "buy new machine",
    "buy a new machine",
    "buy another machine",
    "purchase machine",
    "purchase a machine",
    "need a machine",
    "need new machine",
    "looking for machine",
    "looking for a measuring machine",
    "inspection machine",
    "measuring machine",
    "want to buy",
    "interested in machine",
    "select machine",
    "choose machine",
]

_CATALOG_KEYWORDS = [
    "show all machines",
    "show machines",
    "all machines",
    "machine catalogue",
    "machine catalog",
    "product catalogue",
    "product catalog",
    "product range",
    "machine range",
    "what machines do you sell",
    "what machines do you have",
    "what products do you have",
    "show product range",
    "show me the details of all machine",
    "details of all machines",
    "complete catalogue",
    "full catalogue",
    "complete catalog",
    "full catalog",
]

_CATEGORY_KEYWORDS = [
    "cable / wire",
    "cable",
    "wire",
    "spring",
    "springs",
    "rubber",
    "rubber seals",
    "seal",
    "seals",
    "profile",
    "small parts",
    "small precision parts",
    "precision parts",
    "cutting tools",
    "cutting tool",
    "tool room",
    "3d components",
    "3d measurement",
    "electronics",
    "pcb",
    "surface defect",
    "fibre",
    "fiber",
    "automotive",
    "aerospace",
    "medical",
    "die",
    "drawing die",
    "o-ring",
    "oring",
    "gasket",
]

_PRODUCT_KEYWORDS = [
    "projector",
    "vmm",
    "cmm",
    "ocmm",
    "vision",
    "microscope",
    "genie",
    "measuring",
    "measurement",
    "inspector",
    "magnifier",
    "profile",
    "cable genie",
    "seal genie",
    "part genie",
    "spring genie",
    "tool inspector",
    "tool maker",
    "dittomix",
    "video measuring",
    "coordinate measuring",
    "optical cmm",
    "profile projector",
    "camera based",
    "camera-based",
    "digital microscope",
    "maxy",
    "fibre genie",
    "fiber genie",
    "cable slicing",
    "cable testing",
    "sipcon machine",
    "machine details",
    "specs",
    "specification",
    "specifications",
]

_COMPARISON_KEYWORDS = [
    "difference",
    "versus",
    "compare",
    "comparison",
    "between",
    "which is better",
    "vs",
    "better between",
    "compare models",
    "compare products",
]

_PRICING_KEYWORDS = [
    "price",
    "cost",
    "pricing",
    "budget",
    "quote",
    "quotation",
    "discount",
    "how much",
    "commercial",
    "proposal",
    "offer",
    "get a quote",
    "get quote",
    "request quotation",
]

_DEMO_KEYWORDS = [
    "demo",
    "book demo",
    "book a demo",
    "schedule demo",
    "live demo",
    "online demo",
    "onsite demo",
    "on site demo",
    "machine demo",
    "see machine working",
]

_SERVICE_KEYWORDS = [
    "service",
    "repair",
    "maintenance",
    "engineer",
    "technician",
    "onsite support",
    "on site support",
    "on-site support",
    "site visit",
    "machine service",
    "servicing",
    "request engineer",
    "engineer visit",
]

_SUPPORT_ISSUE_KEYWORDS = [
    "issue",
    "problem",
    "error",
    "not working",
    "not opening",
    "not start",
    "not starting",
    "broken",
    "crash",
    "freeze",
    "freezing",
    "blurry",
    "camera issue",
    "edge detection",
    "wrong measurement",
    "dongle",
    "license",
    "software issue",
    "axis stuck",
    "stage stuck",
    "machine down",
    "stopped working",
    "production stop",
]

_CALIBRATION_KEYWORDS = [
    "calibration",
    "calibrate",
    "certificate",
    "accuracy",
    "recalibration",
    "measurement wrong",
    "reading wrong",
    "schedule calibration",
    "get certificate",
]

_SPARE_PART_KEYWORDS = [
    "spare",
    "spare part",
    "spare parts",
    "replacement part",
    "lens",
    "bulb",
    "lamp",
    "camera replacement",
    "joystick",
    "led ring",
    "order spare parts",
]

_AMC_WARRANTY_KEYWORDS = [
    "amc",
    "warranty",
    "annual maintenance",
    "maintenance contract",
    "renew amc",
    "amc renewal",
    "warranty coverage",
]

_COMPLAINT_KEYWORDS = [
    "complaint",
    "not satisfied",
    "poor service",
    "bad service",
    "same issue",
    "repeat issue",
    "not solved",
    "engineer did not come",
    "report issue",
]

_CONTACT_KEYWORDS = [
    "contact",
    "phone",
    "whatsapp",
    "support number",
    "customer care",
    "call support",
    "email",
    "address",
    "talk to expert",
    "expert",
]

_WORKFLOW_DETAIL_KEYWORDS = [
    "cross-section",
    "cross section",
    "insulation thickness",
    "concentricity",
    "ovality",
    "fibre cable",
    "fiber cable",
    "sample preparation",
    "coil count",
    "pitch",
    "diameter",
    "free length",
    "profile tolerance",
    "surface defect inspection",
    "surface defects",
    "dimensional measurement",
    "magnification",
    "documentation",
    "reporting",
    "occasional inspection",
    "daily qc",
    "high-volume production",
    "high volume production",
    "100% inline inspection",
    "inline inspection",
    "manual inspection",
    "semi-automatic",
    "fully automatic",
]


# ---------------------------------------------------------------------------
# High-level checks
# ---------------------------------------------------------------------------

def _is_strong_sales(text: str) -> bool:
    return (
        _contains_any(text, _BUYING_KEYWORDS)
        or _contains_any(text, _GUIDED_SELECTION_KEYWORDS)
        or _contains_any(text, _CATALOG_KEYWORDS)
        or _contains_any(text, _PRICING_KEYWORDS)
        or _contains_any(text, _DEMO_KEYWORDS)
        or _contains_any(text, _COMPARISON_KEYWORDS)
        or "new machine" in _normalize(text)
        or "another machine" in _normalize(text)
    )


def _is_support_context(text: str) -> bool:
    return (
        _contains_any(text, _SERVICE_KEYWORDS)
        or _contains_any(text, _SUPPORT_ISSUE_KEYWORDS)
        or _contains_any(text, _CALIBRATION_KEYWORDS)
        or _contains_any(text, _SPARE_PART_KEYWORDS)
        or _contains_any(text, _AMC_WARRANTY_KEYWORDS)
        or _contains_any(text, _COMPLAINT_KEYWORDS)
    )


def _is_workflow_button(text: str) -> bool:
    normalized = _normalize(text)
    return (
        _contains_any(normalized, _CATEGORY_KEYWORDS)
        or _contains_any(normalized, _WORKFLOW_DETAIL_KEYWORDS)
        or normalized in {"not sure", "others", "other", "start again"}
    )


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

def classify_intent(user_input: str) -> IntentClassification:
    text = user_input or ""
    normalized = _normalize(text)

    if not normalized:
        return IntentClassification(intent="general_support", confidence=0.4)

    # Exact greeting only. "Hi I need quote" must not become GREETING.
    if _is_exact_or_short_greeting(normalized):
        return IntentClassification(intent="GREETING", confidence=0.95)

    # Commercial actions should win over generic support/contact.
    if _contains_any(normalized, _PRICING_KEYWORDS):
        return IntentClassification(intent="pricing_quote", confidence=0.94)

    if _contains_any(normalized, _DEMO_KEYWORDS):
        return IntentClassification(intent="demo_request", confidence=0.94)

    if _contains_any(normalized, _COMPARISON_KEYWORDS):
        return IntentClassification(intent="model_comparison", confidence=0.92)

    # Guided workflow / category / stale button labels.
    if _is_workflow_button(normalized):
        return IntentClassification(intent="machine_selection", confidence=0.92)

    if _contains_any(normalized, _GUIDED_SELECTION_KEYWORDS):
        return IntentClassification(intent="machine_selection", confidence=0.95)

    if _contains_any(normalized, _BUYING_KEYWORDS):
        return IntentClassification(intent="machine_selection", confidence=0.92)

    if _contains_any(normalized, _CATALOG_KEYWORDS):
        return IntentClassification(intent="product_catalog", confidence=0.9)

    # Support/service. Do not steal strong sales phrases.
    strong_sales = _is_strong_sales(normalized)

    if _contains_any(normalized, _COMPLAINT_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="complaint", confidence=0.92)

    if _contains_any(normalized, _SPARE_PART_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="spare_parts", confidence=0.9)

    if _contains_any(normalized, _CALIBRATION_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="calibration_service", confidence=0.9)

    if _contains_any(normalized, _AMC_WARRANTY_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="amc_warranty", confidence=0.9)

    if _contains_any(normalized, _SERVICE_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="service_issue", confidence=0.88)

    if _contains_any(normalized, _SUPPORT_ISSUE_KEYWORDS) and not strong_sales:
        return IntentClassification(intent="service_issue", confidence=0.9)

    # Contact can be sales or support depending on wording.
    if _contains_any(normalized, _CONTACT_KEYWORDS):
        if _contains_any(normalized, _PRICING_KEYWORDS):
            return IntentClassification(intent="pricing_quote", confidence=0.9)
        if _contains_any(normalized, _DEMO_KEYWORDS):
            return IntentClassification(intent="demo_request", confidence=0.9)
        if "expert" in normalized or "talk to expert" in normalized:
            return IntentClassification(intent="machine_selection", confidence=0.84)
        return IntentClassification(intent="contact_support", confidence=0.84)

    if _contains_any(normalized, _PRODUCT_KEYWORDS):
        return IntentClassification(intent="product_information", confidence=0.88)

    if _has_question_word(normalized):
        return IntentClassification(intent="product_information", confidence=0.65)

    # Safe default.
    return IntentClassification(intent="general_support", confidence=0.5)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

_ENTITY_PATTERNS = {
    "name": re.compile(
        r"\b(?:my name is|i am|i'm|this is)\s+([A-Za-z][A-Za-z\s.]{1,40})",
        re.IGNORECASE,
    ),
    "company": re.compile(
        r"\b(?:company|firm|organization|organisation|factory)\s*(?:is\s+|:?\s*)([A-Za-z0-9&.,\-\s]{2,70})",
        re.IGNORECASE,
    ),
    "industry": re.compile(
        r"\b(?:in|from)\s+(?:the\s+)?([A-Za-z\s]{3,40})\s+(?:industry|sector|field)",
        re.IGNORECASE,
    ),
    "use_case": re.compile(
        r"(?:for|to|need to|want to|measure|inspect|checking|check)\s+(.+?)(?:\.|,|\s{2,}|$)",
        re.IGNORECASE,
    ),
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}")


def _detect_industry_from_keywords(text: str) -> str | None:
    normalized = _normalize(text)

    industry_map = {
        "cable_wire": [
            "cable",
            "wire",
            "fibre",
            "fiber",
            "insulation",
            "concentricity",
            "ovality",
            "cross section",
            "cross-section",
        ],
        "spring": [
            "spring",
            "springs",
            "coil",
            "pitch",
            "free length",
        ],
        "rubber_seal": [
            "rubber",
            "seal",
            "seals",
            "o-ring",
            "oring",
            "gasket",
            "rubber profile",
            "rubber profiles",
        ],
        "small_parts": [
            "small part",
            "small parts",
            "precision part",
            "precision parts",
            "fastener",
            "fasteners",
            "gear",
            "gears",
            "shaft",
        ],
        "cutting_tool": [
            "cutting tool",
            "cutting tools",
            "drill",
            "drills",
            "reamer",
            "reamers",
            "end mill",
            "end mills",
            "tool room",
        ],
        "three_d": [
            "3d",
            "3d component",
            "3d components",
            "complex part",
            "coordinate",
            "free-form",
            "free form",
        ],
        "electronics": [
            "electronics",
            "pcb",
            "surface defect",
            "surface defects",
            "circuit",
            "solder",
        ],
    }

    for industry, words in industry_map.items():
        if any(word in normalized for word in words):
            return industry

    return None


def _detect_product_from_keywords(text: str) -> str | None:
    try:
        from app.models import find_product_name

        product = find_product_name(text)
        if product:
            return product
    except Exception:
        pass

    try:
        from app.models import _PRODUCT_INFO

        normalized = _normalize(text)

        aliases = {
            "vmm": "Video Measuring Machine",
            "video measuring": "Video Measuring Machine",
            "cmm": "Coordinate Measuring Machine",
            "ocmm": "Optical CMM",
            "optical cmm": "Optical CMM",
            "profile projector": "Profile Projector",
            "part genie": "Part Genie",
            "cable genie": "Cable Genie",
            "fibre genie": "Fibre Genie",
            "fiber genie": "Fibre Genie",
            "spring genie": "Spring Genie",
            "seal genie": "Seal Genie",
            "tool inspector": "Tool Inspector",
            "tool maker": "Tool Maker's Microscope",
            "maxy": "MAXY Digital Microscope",
            "digital microscope": "MAXY Digital Microscope",
            "cable slicing": "Cable Slicing Solutions",
        }

        for alias, product in aliases.items():
            if alias in normalized and product in _PRODUCT_INFO:
                return product

        for product_name, info in _PRODUCT_INFO.items():
            if product_name.lower() in normalized:
                return product_name

            for kw in info.get("keywords", []):
                clean_kw = str(kw or "").lower().strip()
                if clean_kw and clean_kw in normalized:
                    return product_name

    except Exception:
        pass

    return None


def _extract_use_case(text: str) -> str | None:
    match = _ENTITY_PATTERNS["use_case"].search(text or "")
    if match:
        value = match.group(1).strip()
        if value and len(value) <= 160:
            return value

    normalized = _normalize(text)
    if any(word in normalized for word in ["measure", "inspect", "checking", "check", "qc", "quality"]):
        return str(text or "").strip()[:180]

    return None


def extract_entities(user_input: str) -> ExtractedEntities:
    text = user_input or ""
    entities: dict[str, str | None] = {}

    for field, pattern in _ENTITY_PATTERNS.items():
        match = pattern.search(text)
        entities[field] = match.group(1).strip() if match else None

    keyword_industry = _detect_industry_from_keywords(text)
    if keyword_industry and not entities.get("industry"):
        entities["industry"] = keyword_industry

    use_case = _extract_use_case(text)
    if use_case and not entities.get("use_case"):
        entities["use_case"] = use_case

    # Keep compatibility with older ExtractedEntities model. If the updated
    # model supports product/email/phone, include them; otherwise Pydantic may
    # ignore extras depending on config.
    email_match = _EMAIL_RE.search(text)
    phone_match = _PHONE_RE.search(text)
    product_name = _detect_product_from_keywords(text)

    if email_match:
        entities["email"] = email_match.group(0)
    if phone_match:
        entities["phone"] = phone_match.group(0)
    if product_name:
        entities["product_name"] = product_name

    try:
        return ExtractedEntities(**entities)
    except Exception:
        # Fallback for older strict models with fewer fields.
        safe_entities = {
            key: entities.get(key)
            for key in ["name", "company", "industry", "use_case"]
        }
        return ExtractedEntities(**safe_entities)