"""State-based workflow router for SIPCON new-customer sales discovery.

Drop this file in:
    backend/app/services/workflow_router.py

This upgraded version fixes:
- repeated "Not Sure" loops, even when history is the only reliable signal
- post-recommendation lock blocking real product-detail questions
- model-number questions such as SVI-PQ-36
- comparison queries such as "VMM and MAXY compare it"
- quote/demo context loss after recommendations or comparisons
- mixed knowledge-base snippets such as Spring Genie showing Seal Genie details
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import re


# -----------------------------------------------------------------------------
# Public contracts used by chat.py
# -----------------------------------------------------------------------------

@dataclass
class WorkflowState:
    stage: str = "idle"  # idle | await_category | await_detail | await_frequency | recommended
    category: str | None = None
    detail: str | None = None
    frequency: str | None = None
    products: list[str] = field(default_factory=list)
    pending_action: str | None = None  # specs | quote | demo | compare | expert
    last_recommendation_key: str | None = None
    last_user_message: str | None = None
    repeat_count: int = 0

    # Extra context for natural follow-up questions after cards/specs.
    last_product: str | None = None
    last_model: str | None = None
    last_compared_products: list[str] = field(default_factory=list)


@dataclass
class WorkflowResult:
    handled: bool = False
    text: str = ""
    buttons: list[str] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    form_type: str | None = None
    intent: str = "workflow"
    metadata: dict[str, Any] = field(default_factory=dict)


# -----------------------------------------------------------------------------
# Static workflow data
# -----------------------------------------------------------------------------

CATEGORY_BUTTONS = [
    "Cable / Wire",
    "Springs",
    "Rubber Seals / Profiles",
    "Small Precision Parts",
    "Cutting Tools",
    "3D Components",
    "Electronics / PCB",
    " Talk to Expert",
]

CATEGORY_EXAMPLE_BUTTONS = [
    "Wire / Cable",
    "Rubber Gasket",
    "Metal Gear / Fastener",
    "Cutting Tool",
    "Spring",
    "PCB / Electronics",
    "Talk to Expert",
]

USAGE_BUTTONS = [
    "Occasional Inspection",
    "Daily QC",
    "High-Volume Production",
    "100% Inline Inspection",
    "Manual Inspection",
    "Talk to Expert",
]

FREQUENCY_BUTTONS = [
    "Occasional Inspection",
    "Daily QC",
    "High-Volume Production",
    "100% Inline Inspection",
    "Not Sure",
]

POST_RECOMMENDATION_BUTTONS = [
    " View Specs",
    "Compare Models",
    " Book a Demo",
    "Get a Quote",
]

GENERAL_RECOMMENDATION_PRODUCTS = [
    "Video Measuring Machine",
    "Part Genie",
    "Profile Projector",
]

BUY_PRODUCT_RE = re.compile(r"\b(buy|purchase|order|want\s+to\s+buy|interested\s+in\s+buying)\b", re.I)

CATEGORY_DATA: dict[str, dict[str, Any]] = {
    "cable": {
        "label": "Cable / Wire",
        "detail_question": "Got it — you are looking at a cable/wire inspection need.\n\nWhat is the main check you want to perform?",
        "detail_buttons": ["Cross-section", "Insulation Thickness", "Concentricity / Ovality", "Fibre Cable", "Sample Preparation", "Not Sure"],
        "products": ["Cable Genie", "Fibre Genie", "Cable Slicing Solutions"],
    },
    "spring": {
        "label": "Springs",
        "detail_question": "Good. For spring inspection, what parameter matters most for you?",
        "detail_buttons": ["Coil Count", "Pitch", "Diameter", "Free Length / Height", "Profile Tolerance", "Not Sure"],
        "products": ["Spring Genie", "Part Genie"],
    },
    "rubber": {
        "label": "Rubber Seals / Profiles",
        "detail_question": "Understood. Which type of rubber part do you mainly inspect?",
        "detail_buttons": ["O-Ring", "Gasket", "Door Seal", "Windshield Profile", "Rubber Extrusion", "Not Sure"],
        "products": ["Seal Genie", "Profile Projector", "Camera-Based Profile Projector"],
    },
    "parts": {
        "label": "Small Precision Parts",
        "detail_question": "Great. For small precision parts, what matters more in your inspection?",
        "detail_buttons": ["Fast One-Click QC", "Detailed Measurement", "2D Profile", "3D Measurement", "Shop-Floor Inspection", "Not Sure"],
        "products": ["Part Genie", "Video Measuring Machine", "Profile Projector"],
    },
    "tool": {
        "label": "Cutting Tools",
        "detail_question": "Okay. Which cutting-tool inspection do you need most often?",
        "detail_buttons": ["Drills", "End Mills", "Reamers", "Angles / Edges", "Tool Geometry", "Not Sure"],
        "products": ["Tool Inspector", "Tool Maker's Microscope", "MAXY Digital Microscope"],
    },
    "3d": {
        "label": "3D Components",
        "detail_question": "Got it. For 3D components, what type of measurement do you prefer?",
        "detail_buttons": ["Contact 3D", "Non-Contact 3D", "2.5D Vision", "Complex Geometry", "Not Sure"],
        "products": ["Coordinate Measuring Machine", "Optical CMM", "Video Measuring Machine"],
    },
    "electronics": {
        "label": "Electronics / PCB",
        "detail_question": "Understood. For electronics/PCB work, what do you need mainly?",
        "detail_buttons": ["Surface Defect Inspection", "Magnification", "Dimensional Measurement", "Documentation / Reporting", "Not Sure"],
        "products": ["MAXY Digital Microscope", "Video Measuring Machine", "Part Genie"],
    },
}

CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("electronics", re.compile(r"\b(electronics|pcb|printed\s+circuit|circuit\s+board|smt)\b", re.I)),
    ("cable", re.compile(r"\b(cable|wire|xlpe|pvc|conductor)\b", re.I)),
    ("spring", re.compile(r"\b(spring|springs|coil|compression|tension|torsion|pitch)\b", re.I)),
    ("rubber", re.compile(r"\b(rubber|seal|seals|o[-\s]?ring|oring|gasket|extrusion|windshield|door\s+seal)\b", re.I)),
    ("tool", re.compile(r"\b(cutting\s+tool|cutting\s+tools|tool\s+room|toolroom|drill|end\s*mill|reamer|cutter)\b", re.I)),
    ("3d", re.compile(r"\b(3d|three\s+dimensional|coordinate|cmm|complex\s+geometry|free\s*form|aerospace|mold|mould|die)\b", re.I)),
    ("parts", re.compile(r"\b(small\s+precision\s+parts|precision\s+parts|fastener|fasteners|gear|gears|shaft|automotive|cnc|shop\s*floor|component|components)\b", re.I)),
]

PRODUCT_ALIASES: dict[str, str] = {
    "vmm": "Video Measuring Machine",
    "video measuring": "Video Measuring Machine",
    "video measuring machine": "Video Measuring Machine",
    "video measuring machines": "Video Measuring Machine",
    "profile projector": "Profile Projector",
    "camera based profile projector": "Camera-Based Profile Projector",
    "camera-based profile projector": "Camera-Based Profile Projector",
    "cmm": "Coordinate Measuring Machine",
    "coordinate measuring machine": "Coordinate Measuring Machine",
    "coordinate measuring": "Coordinate Measuring Machine",
    "ocmm": "Optical CMM",
    "optical cmm": "Optical CMM",
    "part genie": "Part Genie",
    "moving part genie": "Moving Part Genie",
    "in line genie": "In-Line Genie",
    "in-line genie": "In-Line Genie",
    "inline genie": "In-Line Genie",
    "spring genie": "Spring Genie",
    "seal genie": "Seal Genie",
    "die genie": "Die Genie 3D",
    "die genie 3d": "Die Genie 3D",
    "tool inspector": "Tool Inspector",
    "tool maker microscope": "Tool Maker's Microscope",
    "tool maker's microscope": "Tool Maker's Microscope",
    "maxy": "MAXY Digital Microscope",
    "maxy digital microscope": "MAXY Digital Microscope",
    "maxy microscope": "MAXY Digital Microscope",
    "digital microscope": "MAXY Digital Microscope",
    "cable genie": "Cable Genie",
    "fibre genie": "Fibre Genie",
    "fiber genie": "Fibre Genie",
    "cable slicing": "Cable Slicing Solutions",
    "cable slicing machine": "Cable Slicing Solutions",
    "cable slicing solutions": "Cable Slicing Solutions",
    "cable testing portfolio": "Cable Testing Portfolio",
}

# Model aliases. Add more here whenever SIPCON catalogue adds model numbers.
MODEL_TO_PRODUCT: dict[str, str] = {
    # Spring Genie
    "svi-pq-16": "Spring Genie",
    "svi-pq-36": "Spring Genie",
    "svi-pq-64": "Spring Genie",
    "svi-pq-80": "Spring Genie",
    "svi-pq-120": "Spring Genie",
    "svi-pq-144": "Spring Genie",
    # Seal Genie
    "svi-sg-64": "Seal Genie",
    "svi-sg-80": "Seal Genie",
    # VMM / vision family examples
    "svi-img-3d": "Video Measuring Machine",
    "svi-img-m3": "Video Measuring Machine",
    # Cable slicing examples
    "scs-plc": "Cable Slicing Solutions",
    "scs-st": "Cable Slicing Solutions",
}

FALLBACK_PRODUCT_INFO: dict[str, dict[str, Any]] = {
    "Cable Genie": {
        "application": "Cable cross-section measurement",
        "description": "Specialized measurement system for cable cross-section analysis, including insulation thickness, concentricity, and ovality.",
        "applications": ["Cable cross-section", "Insulation thickness", "Concentricity / ovality"],
        "models": [],
        "camera": "Camera and configuration depend on the selected Cable Genie setup.",
    },
    "Fibre Genie": {
        "application": "Fibre cable measurement",
        "description": "Measurement system for optical fibre cables, layer thickness, and fibre/cable section analysis.",
        "applications": ["Fibre cable measurement", "Layer thickness", "Optical cable checks"],
        "models": [],
        "camera": "Camera and optics depend on the fibre inspection configuration.",
    },
    "Cable Slicing Solutions": {
        "application": "Cable sample preparation",
        "description": "Precision cable cutting and preparation system for creating clean cross-section samples for measurement.",
        "applications": ["Cable sample preparation", "Cross-section cutting", "Insulation analysis prep"],
        "models": ["SCS-PLC", "SCS-ST"],
    },
    "Spring Genie": {
        "application": "Spring inspection",
        "description": "One-click inspection system for spring parameters such as coil count, pitch, diameter, free length, height, and profile tolerance.",
        "applications": ["Coil count", "Pitch", "Free length / height", "Diameter", "Profile tolerance"],
        "models": ["SVI-PQ-16", "SVI-PQ-36", "SVI-PQ-64", "SVI-PQ-80", "SVI-PQ-120", "SVI-PQ-144"],
        "camera": "Spring Genie uses camera-based non-contact inspection to capture the spring profile. Dual camera mode is available depending on configuration.",
        "fov": "The model range includes SVI-PQ-16, SVI-PQ-36, SVI-PQ-64, SVI-PQ-80, SVI-PQ-120, and SVI-PQ-144. Exact FOV must be confirmed from the selected model and spring size.",
    },
    "Part Genie": {
        "application": "Quick shop-floor measurement",
        "description": "One-click automated vision measuring system for fast small-part QC with minimal operator skill.",
        "applications": ["Small parts", "Fast QC", "Shop-floor inspection"],
    },
    "Seal Genie": {
        "application": "Rubber seal/profile inspection",
        "description": "Measurement solution for seal, gasket, O-ring, and rubber profile cross-sectional analysis.",
        "applications": ["Seals", "Gaskets", "O-rings", "Rubber profiles"],
        "models": ["SVI-SG-64", "SVI-SG-80"],
        "camera": "Seal Genie commonly uses an industrial camera setup for profile capture. Exact camera depends on selected model/configuration.",
    },
    "Profile Projector": {
        "application": "2D profile inspection",
        "description": "Optical measurement system for projected profile inspection of threads, profiles, tools, and small components.",
        "applications": ["2D profile", "Threads", "Tool-room parts"],
    },
    "Camera-Based Profile Projector": {
        "application": "Digital 2D profile inspection",
        "description": "Camera-based profile projection system for digital comparison, profile checking, and documentation.",
        "applications": ["Digital profile checking", "2D inspection", "Reporting"],
    },
    "Tool Inspector": {
        "application": "Cutting tool inspection",
        "description": "Inspection system for drills, end mills, reamers, cutting angles, edges, diameters, and tool geometry.",
        "applications": ["Drills", "End mills", "Angles / edges", "Tool geometry"],
    },
    "Tool Maker's Microscope": {
        "application": "Tool-room optical inspection",
        "description": "Optical inspection microscope for tool-room components, threads, templates, and small precision parts.",
        "applications": ["Threads", "Templates", "Small components"],
    },
    "MAXY Digital Microscope": {
        "application": "Surface defect analysis",
        "description": "Digital microscope for high-magnification inspection and documentation of small features and surface details.",
        "applications": ["Surface defects", "Magnification", "Visual documentation"],
        "camera": "MAXY is used for visual inspection and magnified digital viewing/documentation. Exact camera/display setup depends on selected model.",
    },
    "Coordinate Measuring Machine": {
        "application": "Contact 3D measurement",
        "description": "High-precision CMM for dimensional measurement of complex 3D components.",
        "applications": ["3D measurement", "Complex geometry", "Contact inspection"],
    },
    "Optical CMM": {
        "application": "Non-contact 3D measurement",
        "description": "Optical coordinate measurement solution for non-contact 3D inspection of complex components.",
        "applications": ["Non-contact 3D", "Optical measurement", "Complex parts"],
    },
    "Video Measuring Machine": {
        "application": "Automated 2D/2.5D/3D measurement",
        "description": "CNC vision system with camera and software auto-measurement tools for dimensional checks and reporting.",
        "applications": ["Dimensional measurement", "2D / 2.5D / 3D", "Reporting"],
        "camera": "VMM uses a camera-based vision system for dimensional measurement, edge detection, DXF overlay, reporting, and optional measurement accessories depending on model.",
    },
    "In-Line Genie": {
        "application": "Inline inspection",
        "description": "Inline inspection solution for production environments where continuous or 100% inspection is required.",
        "applications": ["100% inline inspection", "Production line QC", "Automation"],
    },
}


# -----------------------------------------------------------------------------
# Normalization and classifiers
# -----------------------------------------------------------------------------

def _clean(text: str | None) -> str:
    text = text or ""
    text = re.sub(r"[^\w\s/.'%-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().lower()


def _dedupe_buttons(buttons: list[str], limit: int | None = None) -> list[str]:
    cleaned = list(dict.fromkeys([b for b in buttons if b]))
    return cleaned[:limit] if limit else cleaned


def _history_user_text(history: str = "") -> str:
    """Extract user messages from simple 'User:' history strings.

    If history is not formatted, return the raw history so safeguards still work.
    """
    if not history:
        return ""
    user_lines = []
    for line in history.splitlines():
        line = line.strip()
        if line.lower().startswith("user:"):
            user_lines.append(line[5:].strip())
    return "\n".join(user_lines) if user_lines else history


def _not_sure_count(history: str = "", current_message: str = "") -> int:
    text = (_history_user_text(history) + "\n" + (current_message or "")).lower()
    return len(re.findall(r"(?:^|\n|\b)(?:❓\s*)?not\s+sure\b", text))


def _detect_model(message: str | None) -> tuple[str | None, str | None]:
    q = _clean(message)
    if not q:
        return None, None

    # Preserve hyphens for exact model matching.
    for model, product in MODEL_TO_PRODUCT.items():
        if model in q:
            return model.upper(), product

    # Generic model fallback.
    # Important: do NOT treat normal words such as "spring" as an SP model.
    # Accept model-like strings only when they contain a digit, hyphenated code,
    # or known machine-code prefix such as SVI/SCS/SMS/STM/SPN.
    m = re.search(r"\b((?:svi|scs|sms|stm|spn)[-\s]?[a-z0-9]+(?:[-/][a-z0-9]+)*|sp[-\s]?[a-z0-9]+(?:[-/][a-z0-9]+)*)\b", q, re.I)
    if m:
        raw_model = m.group(1).replace(" ", "-").upper()
        if not (re.search(r"\d", raw_model) or "-" in raw_model):
            return None, None
        product = MODEL_TO_PRODUCT.get(raw_model.lower())
        return raw_model, product

    return None, None


def _detect_category(message: str | None) -> str | None:
    q = _clean(message)
    if not q:
        return None

    exact = {
        "cable / wire": "cable",
        "cable wire": "cable",
        "springs": "spring",
        "rubber seals / profiles": "rubber",
        "rubber seals profiles": "rubber",
        "small precision parts": "parts",
        "cutting tools": "tool",
        "3d components": "3d",
        "electronics / pcb": "electronics",
        "electronics pcb": "electronics",
        "pcb inspection": "electronics",
        "wire / cable": "cable",
        "rubber gasket": "rubber",
        "metal gear / fastener": "parts",
        "cutting tool": "tool",
        "spring": "spring",
        "pcb / electronics": "electronics",
    }
    for phrase, key in exact.items():
        if q == phrase or phrase in q:
            return key

    for key, pattern in CATEGORY_PATTERNS:
        if pattern.search(q):
            return key
    return None


def _infer_category_from_detail(message: str | None) -> str | None:
    q = _clean(message)
    if re.search(r"\b(cross section|cross-section|insulation|concentricity|ovality|fibre|fiber|sample preparation|sample prep|cable slicing)\b", q):
        return "cable"
    if re.search(r"\b(drill|drills|end mill|end mills|reamer|reamers|angle|angles|edge|edges|tool geometry)\b", q):
        return "tool"
    if re.search(r"\b(surface defect|surface defects|magnification|solder|documentation|reporting|dimensional measurement)\b", q):
        return "electronics"
    if re.search(r"\b(coil count|coil|pitch|free length|profile tolerance)\b", q):
        return "spring"
    if re.search(r"\b(o-ring|oring|gasket|door seal|windshield|rubber extrusion)\b", q):
        return "rubber"
    return None


def _detect_detail(message: str | None, category: str | None = None) -> str | None:
    q = _clean(message)
    if not q:
        return None

    if "not sure" in q:
        return "not_sure"

    if category == "cable":
        if re.search(r"\b(sample preparation|sample prep|slicing|cutting sample|cable slicing)\b", q):
            return "sample_preparation"
        if re.search(r"\b(fibre|fiber|optical cable)\b", q):
            return "fibre"
        if re.search(r"\b(insulation|insulation thickness)\b", q):
            return "insulation_thickness"
        if re.search(r"\b(concentricity|ovality)\b", q):
            return "concentricity_ovality"
        if re.search(r"\b(cross section|cross-section|section)\b", q):
            return "cross_section"

    if category == "electronics":
        if re.search(r"\b(surface defect|surface defects|defect|solder|visual)\b", q):
            return "surface_defect"
        if re.search(r"\b(magnification|microscope|zoom)\b", q):
            return "magnification"
        if re.search(r"\b(dimensional|dimension|measurement|measure)\b", q):
            return "dimensional"
        if re.search(r"\b(reporting|documentation|report|document)\b", q):
            return "reporting"

    if category == "tool":
        if re.search(r"\b(drill|drills)\b", q):
            return "drills"
        if re.search(r"\b(end mill|end mills)\b", q):
            return "end_mills"
        if re.search(r"\b(reamer|reamers)\b", q):
            return "reamers"
        if re.search(r"\b(angle|angles|edge|edges|geometry)\b", q):
            return "tool_geometry"
        if re.search(r"\b(surface|defect|wear|magnification|documentation)\b", q):
            return "visual_tool_check"

    if category == "parts":
        if re.search(r"\b(fast one click|fast one-click|one click|one-click|shop floor|daily qc|high volume)\b", q):
            return "fast_qc"
        if re.search(r"\b(detailed|dimensional|measurement|reporting|documentation)\b", q):
            return "dimensional"
        if re.search(r"\b(2d profile|profile)\b", q):
            return "profile_2d"
        if re.search(r"\b(3d|three dimensional)\b", q):
            return "3d"

    if category == "spring":
        if re.search(r"\b(coil count|coil)\b", q):
            return "coil_count"
        if re.search(r"\b(pitch)\b", q):
            return "pitch"
        if re.search(r"\b(diameter)\b", q):
            return "diameter"
        if re.search(r"\b(free length|height)\b", q):
            return "free_length"
        if re.search(r"\b(profile tolerance|tolerance)\b", q):
            return "profile_tolerance"

    if category == "rubber":
        if re.search(r"\b(o-ring|oring)\b", q):
            return "oring"
        if re.search(r"\b(gasket)\b", q):
            return "gasket"
        if re.search(r"\b(door seal|windshield|extrusion|rubber extrusion|profile)\b", q):
            return "profile"

    if category == "3d":
        if re.search(r"\b(non contact|non-contact|optical)\b", q):
            return "non_contact_3d"
        if re.search(r"\b(contact 3d|contact)\b", q):
            return "contact_3d"
        if re.search(r"\b(2.5d|vision)\b", q):
            return "vision_25d"
        if re.search(r"\b(complex geometry|complex|free form)\b", q):
            return "complex_geometry"

    if re.search(r"\b(dimensional|dimension|measurement|measure|diameter|profile|geometry|angle|edge|pitch|height|tolerance|reporting|documentation)\b", q):
        return "dimensional"
    if re.search(r"\b(surface|defect|magnification|microscope|visual)\b", q):
        return "visual"
    return None


def _detect_frequency(message: str | None) -> str | None:
    q = _clean(message)
    if not q:
        return None
    if "not sure" in q:
        return "not_sure"
    if re.search(r"\b(manual|manually)\b", q):
        return "manual"
    if re.search(r"\b(100\s*%|inline|in-line|line inspection|continuous)\b", q):
        return "100_inline"
    if re.search(r"\b(high volume|high-volume|mass production|production)\b", q):
        return "high_volume"
    if re.search(r"\b(daily qc|daily|regular qc|quality control|qc)\b", q):
        return "daily_qc"
    if re.search(r"\b(occasional|sometimes|sample check|few samples)\b", q):
        return "occasional"
    return None


def _is_broad_buy_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(r"\b(want to buy|buy a new machine|buy new machine|purchase|looking for|need a machine|need new machine|new machine|which suits me|guide me|recommend|recommendation|suggest|suggestion|advise|advice|what i want to take|which machine should i take|which machine to take|help me choose|help me select)\b", q))


def _is_catalog_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(r"\b(show all|show all the machines|all machines|all products|catalog|catalogue|complete range|full range|product range|machine range|show me all)\b", q))


def _is_show_machine_categories_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(
        r"\b(show machine categories|machine categories|show categories|view categories|category menu|show category|product categories|machine type|machine types)\b",
        q,
    ))


def _detect_product(message: str | None, candidates: list[str] | None = None) -> str | None:
    q = _clean(message)
    if not q:
        return None

    model, model_product = _detect_model(message)
    if model_product:
        return model_product

    search_names = list(candidates or [])
    search_names.extend(PRODUCT_ALIASES.values())
    seen: set[str] = set()

    # Longest names first so "MAXY Digital Microscope" wins over "microscope".
    for product in sorted(search_names, key=lambda x: len(_clean(x)), reverse=True):
        if not product or product in seen:
            continue
        seen.add(product)
        if _clean(product) in q:
            return product

    for alias, product in sorted(PRODUCT_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", q):
            return product
    return None


def _extract_products(message: str | None, candidates: list[str] | None = None) -> list[str]:
    q = _clean(message)
    if not q:
        return []

    products: list[str] = []
    search_aliases = dict(PRODUCT_ALIASES)

    for product in candidates or []:
        search_aliases[_clean(product)] = product

    for model, product in MODEL_TO_PRODUCT.items():
        if model in q and product not in products:
            products.append(product)

    for alias, product in sorted(search_aliases.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", q) and product not in products:
            products.append(product)

    return products


def _is_specs_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(r"\b(view specs|view full specs|full specs|specs|specification|specifications|technical details|machine specifications|read more|details)\b", q))


def _commercial_action(message: str | None) -> str | None:
    q = _clean(message)
    if re.search(r"\b(get quote|get a quote|quote|quotation|get price|price|cost|pricing)\b", q):
        return "quote"
    if re.search(r"\b(book demo|book a demo|demo|schedule demo|live demo)\b", q):
        return "demo"
    if re.search(r"\b(compare|campare|comparison|compare models|compare products|vs|versus|difference)\b", q):
        return "compare"
    if re.search(r"\b(talk to expert|talk to sales|expert|general guidance|general guide|callback|call me|contact me)\b", q):
        return "expert"
    return None


def _is_support_button(message: str | None) -> bool:
    """Existing-customer support actions must stay in support/RAG flow."""
    q = _clean(message)
    return bool(re.search(
        r"\b(call support|support|amc renewal|renew amc|amc|request engineer|engineer visit|"
        r"schedule calibration|calibration|order spare parts|spare parts|get certificate|"
        r"report issue|complaint|software help)\b",
        q,
    ))


def _is_my_machine_details_request(message: str | None) -> bool:
    """Existing customer asks for the machine entered at login."""
    q = _clean(message)
    return bool(re.search(
        r"\b(show me my machine details|show my machine details|my machine details|"
        r"machine details|my machine info|my machine information|show my machine|"
        r"registered machine|my registered machine|my machine specification|"
        r"my machine specifications|show me my machine|show registered machine)\b",
        q,
    ))


def _machine_only_details_text(product: str, entered_machine_name: str | None = None) -> str:
    """Return machine-level details only. Do not use or display model number."""
    info = _product_info(product)
    application = info.get("application") or (info.get("applications") or ["Precision inspection"])[0]
    description = info.get("description") or "SIPCON precision measurement solution for industrial inspection and quality control."
    applications = info.get("applications") or []
    camera = info.get("camera")

    lines = [
        f"Here are the details for your registered machine: **{product}**.",
        "",
        f"**Best for:** {application}",
        f"**What it does:** {description}",
    ]

    if applications:
        lines.append("")
        lines.append("**Common uses:**")
        for item in applications[:5]:
            lines.append(f"- {item}")

    if camera:
        lines.append("")
        lines.append(f"**Camera/inspection note:** {camera}")

    lines.append("")
    lines.append("What would you like to do next?")

    return "\n".join(lines)


def _is_other_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(
        r"\b(other|others|another option|other option|different option|different machine|different requirement|change requirement|change category|new requirement|start again|restart|reset|back)\b",
        q,
    ))


def _is_suggestion_request(message: str | None) -> bool:
    q = _clean(message)
    return bool(re.search(
        r"\b(confused|suggest|suggestion|recommend|recommendation|guidance|guide|guide me|"
        r"better guidance|proper machine|right machine|right model|as per my requirement|"
        r"according to my requirement|what should i take|what should i buy|which should i buy|"
        r"which one should i take|which machine should i take|best option|best machine|"
        r"help me choose|help me select)\b",
        q,
    ))


def _reset_state(state: WorkflowState, stage: str = "await_category") -> None:
    state.stage = stage
    state.category = None
    state.detail = None
    state.frequency = None
    state.products = []
    state.pending_action = None
    state.last_recommendation_key = None
    state.last_product = None
    state.last_model = None
    state.last_compared_products = []


def _active_products(state: WorkflowState) -> list[str]:
    products = state.products or state.last_compared_products
    if not products and state.last_product:
        products = [state.last_product]
    return products


# -----------------------------------------------------------------------------
# Product information helpers
# -----------------------------------------------------------------------------

def _product_info(product: str) -> dict[str, Any]:
    try:
        from app.models import _PRODUCT_INFO  # type: ignore
        info = _PRODUCT_INFO.get(product)
        if info:
            merged = dict(FALLBACK_PRODUCT_INFO.get(product, {}))
            merged.update(info)
            return merged
    except Exception:
        pass
    return FALLBACK_PRODUCT_INFO.get(product, {})


def _all_known_product_names() -> list[str]:
    names = set(FALLBACK_PRODUCT_INFO.keys())
    try:
        from app.models import _PRODUCT_INFO  # type: ignore
        names.update(_PRODUCT_INFO.keys())
    except Exception:
        pass
    return sorted(names, key=len, reverse=True)


def _focus_content_on_product(product: str, content: str) -> str:
    """Trim KB chunk around the selected product to avoid mixed product answers."""
    text = content or ""
    if not text.strip():
        return ""

    lower = text.lower()
    product_lower = product.lower()

    anchors = [
        f"product name {product_lower}",
        product_lower,
    ]
    for model, model_product in MODEL_TO_PRODUCT.items():
        if model_product == product:
            anchors.append(model)

    positions = [lower.find(a) for a in anchors if a and lower.find(a) != -1]
    if not positions:
        return ""

    start = min(positions)
    focused = text[start:]

    # If another product section starts after this product, stop there.
    other_names = [n for n in _all_known_product_names() if n.lower() != product_lower]
    cut_positions = []
    focused_lower = focused.lower()
    for name in other_names:
        idx = focused_lower.find(f"product name {name.lower()}", 20)
        if idx != -1:
            cut_positions.append(idx)
    if cut_positions:
        focused = focused[:min(cut_positions)]

    return focused


def _clean_kb_snippet(text: str, limit: int = 1400) -> str:
    text = re.sub(r"#+\s*", "", text or "")
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip() + "…"
    return text


def _compact_kb_points_for_product(product: str) -> dict[str, list[str]]:
    """Return compact KB-derived points without mixing other product sections."""
    result = {
        "features": [],
        "specs": [],
        "models": [],
        "applications": [],
    }

    def add_unique(bucket: str, value: str, limit: int = 6) -> None:
        value = re.sub(r"\s+", " ", str(value or "")).strip(" -•:;\n\t")
        if not value or len(value) < 4:
            return
        if len(value) > 130:
            value = value[:127].rsplit(" ", 1)[0] + "…"
        lower = value.lower()
        if lower not in {v.lower() for v in result[bucket]} and len(result[bucket]) < limit:
            result[bucket].append(value)

    try:
        from app.services.rag_services import rag_service  # type: ignore

        snippets = []
        queries = [
            f'"{product}" models specifications camera accuracy fov',
            f'"{product}" key features applications measurable parameters',
        ]

        for query in queries:
            for row in rag_service.search(query) or []:
                raw = str(row.get("content", ""))
                focused = _focus_content_on_product(product, raw)
                if not focused:
                    continue
                content = _clean_kb_snippet(focused, limit=1200)
                if content:
                    snippets.append(content)
                if len(snippets) >= 3:
                    break
            if len(snippets) >= 3:
                break

        text = "\n".join(snippets)

        for model, model_product in MODEL_TO_PRODUCT.items():
            if model_product == product and model.upper() not in result["models"]:
                add_unique("models", model.upper(), limit=8)

        for m in re.finditer(r"\b(?:SVI|MAXY|SCS|SMS|STM|SPN|SP|SCS-PLC|SCS-ST)[A-Z0-9\-/]*\b", text, flags=re.I):
            model = m.group(0).upper()
            model_product = MODEL_TO_PRODUCT.get(model.lower())
            if not model_product or model_product == product:
                add_unique("models", model, limit=8)

        spec_patterns = [
            r"(?:accuracy|repeatability|resolution|magnification|field of view|fov|load capacity|power supply|measuring range|screen size|camera|dual camera)[^\n.]{0,120}",
            r"(?:PDF|DXF|Excel|CSV|IGES|STL|SIPMEAS|SPC)[^\n.]{0,90}",
            r"(?:length|width|diameter|straightness|roundness|parallelism|position|thread|chamfer|area|coil|pitch|free length|height)[^\n.]{0,90}",
        ]
        for pat in spec_patterns:
            for m in re.finditer(pat, text, flags=re.I):
                add_unique("specs", m.group(0), limit=8)

        for line in re.split(r"[\n•]+", text):
            clean = re.sub(r"\s+", " ", line).strip()
            if not clean:
                continue
            if re.search(r"\b(auto|software|measurement|report|edge|camera|inspection|calibration|focus|tool|profile|cross-section|magnification|coil|pitch|spring)\b", clean, re.I):
                add_unique("features", clean, limit=6)
    except Exception:
        pass

    info = _product_info(product)
    for app in info.get("applications", []) or []:
        add_unique("applications", app, limit=6)
    for model in info.get("models", []) or []:
        add_unique("models", model, limit=8)
    if info.get("description"):
        add_unique("features", info.get("description"), limit=6)
    if info.get("camera"):
        add_unique("specs", info.get("camera"), limit=8)
    if info.get("fov"):
        add_unique("specs", info.get("fov"), limit=8)

    return result


def _card(product: str) -> dict[str, Any]:
    info = _product_info(product)
    applications = info.get("applications") or []
    description = info.get("description") or "Precision measurement solution for industrial inspection and quality control."
    application = info.get("application") or (applications[0] if applications else "Precision Metrology")
    return {
        "name": product,
        "application": application,
        "benefit": description,
        "buttons": [
            {"label": "View Specs", "action": f"Tell me the full specifications of {product}"},
            {"label": "Book Demo", "action": f"I want to book a demo for {product}"},
            {"label": "Get Quote", "action": f"I want a quote for {product}"},
        ],
    }


def _detail_card(product: str) -> dict[str, Any]:
    info = _product_info(product)
    compact = _compact_kb_points_for_product(product)
    description = info.get("description") or "SIPCON precision measurement solution for industrial inspection and quality control."
    applications = compact.get("applications") or info.get("applications") or []
    return {
        "name": product,
        "application": applications[0] if applications else (info.get("application") or "Precision metrology"),
        "benefit": description,
        "features": compact.get("features", [])[:6],
        "specs": compact.get("specs", [])[:8],
        "models": compact.get("models", [])[:8],
        "applications": applications[:6],
        "is_detail_card": True,
        "buttons": [
            {"label": "Book Demo", "action": f"I want to book a demo for {product}"},
            {"label": "Get Quote", "action": f"I want a quote for {product}"},
            {"label": "Talk to Expert", "action": f"I want to talk to an expert about {product}"},
        ],
    }


def _specs_text(product: str) -> str:
    info = _product_info(product)
    description = info.get("description") or "SIPCON precision measurement solution for industrial inspection and quality control."
    compact = _compact_kb_points_for_product(product)

    lines = [
        f"Here are compact details for **{product}**.",
        "",
        f"**Best for:** {info.get('application') or (info.get('applications') or ['Precision inspection'])[0]}",
        f"**What it does:** {description}",
    ]

    if compact.get("models"):
        lines.append(f"**Model range:** {', '.join(compact['models'][:8])}")

    # Only show top 2 specs in chat. Full card carries the rest.
    if compact.get("specs"):
        lines.append("**Key notes:**")
        for spec in compact["specs"][:2]:
            lines.append(f"- {spec}")

    lines.append("")
    lines.append("Open the card below for features, model/spec notes, and applications. For final configuration and price, SIPCON’s team should confirm based on your part/application.")
    return "\n".join(lines)


def _product_followup_text(product: str, topic: str, model: str | None = None) -> str:
    info = _product_info(product)
    topic = topic or "general"
    label = f" for **{model}**" if model else ""

    if topic == "camera":
        camera = info.get("camera") or f"{product} uses a camera/optical setup depending on the selected configuration."
        return (
            f"About the camera setup{label} in **{product}**:\n\n"
            f"{camera}\n\n"
            "The exact camera, field of view, and accessory configuration should be confirmed from the selected model and sample size."
        )

    if topic == "model":
        models = info.get("models") or _compact_kb_points_for_product(product).get("models") or []
        model_text = ", ".join(models[:8]) if models else "Model availability should be confirmed by SIPCON based on your application."
        if model:
            return (
                f"**{model}** belongs to the **{product}** range.\n\n"
                "It should be selected based on the required field of view, part size, accuracy expectation, and inspection configuration.\n\n"
                f"Known model range: {model_text}"
            )
        return f"The known **{product}** model range is: {model_text}."

    if topic == "fov":
        fov = info.get("fov") or "Field of view depends on the selected model/configuration."
        return f"For **{product}**, {fov}\n\nPlease confirm the final FOV against your sample size before quotation."

    if topic == "accuracy":
        return (
            f"For **{product}**, accuracy depends on the selected model, calibration, field of view, and application setup.\n\n"
            "For final confirmation, SIPCON should validate your sample size, tolerance, and inspection method."
        )

    if topic == "software":
        return (
            f"**{product}** can be supported with SIPCON measurement/reporting software depending on the configuration.\n\n"
            "Typical software support may include measurement tools, reporting, and analysis features. Final software modules should be confirmed during demo/quotation."
        )

    if topic == "reporting":
        return (
            f"For **{product}**, reporting support depends on the selected software/configuration.\n\n"
            "SIPCON can confirm available report formats, pass/fail output, SPC, and export options during final configuration."
        )

    return _specs_text(product)


def _detect_followup_topic(message: str | None) -> str | None:
    q = _clean(message)
    if not q:
        return None
    if re.search(r"\b(camera|cameras|lens|image|imaging|vision)\b", q):
        return "camera"
    if re.search(r"\b(model|models|range|svi|maxy|series)\b", q):
        return "model"
    if re.search(r"\b(fov|field of view|view size|measuring range|range)\b", q):
        return "fov"
    if re.search(r"\b(accuracy|accurate|repeatability|resolution|precision)\b", q):
        return "accuracy"
    if re.search(r"\b(software|sipmeas|spc|dxf|cad|export)\b", q):
        return "software"
    if re.search(r"\b(report|reports|reporting|certificate|documentation|document)\b", q):
        return "reporting"
    return None


def _is_followup_detail_question(message: str | None) -> bool:
    if _detect_followup_topic(message):
        return True
    q = _clean(message)
    return bool(re.search(r"\b(explain|tell me|what about|how about|details about|about)\b", q))


# -----------------------------------------------------------------------------
# Recommendation builders
# -----------------------------------------------------------------------------

def _rank_products(category: str, detail: str | None, frequency: str | None) -> list[str]:
    base = list(CATEGORY_DATA[category]["products"])

    if category == "cable":
        if detail == "sample_preparation":
            return ["Cable Slicing Solutions", "Cable Genie", "Fibre Genie"]
        if detail == "fibre":
            return ["Fibre Genie", "Cable Genie", "Cable Slicing Solutions"]
        return ["Cable Genie", "Fibre Genie", "Cable Slicing Solutions"]

    if category == "electronics":
        if detail in {"dimensional", "reporting"}:
            return ["Video Measuring Machine", "Part Genie", "MAXY Digital Microscope"]
        return ["MAXY Digital Microscope", "Video Measuring Machine", "Part Genie"]

    if category == "tool":
        if detail == "visual_tool_check":
            return ["MAXY Digital Microscope", "Tool Inspector", "Tool Maker's Microscope"]
        return ["Tool Inspector", "Tool Maker's Microscope", "MAXY Digital Microscope"]

    if category == "parts":
        if frequency == "100_inline":
            return ["In-Line Genie", "Part Genie", "Video Measuring Machine"]
        if detail in {"dimensional", "3d"}:
            return ["Video Measuring Machine", "Part Genie", "Profile Projector"]
        if detail == "profile_2d":
            return ["Profile Projector", "Part Genie", "Video Measuring Machine"]
        return ["Part Genie", "Video Measuring Machine", "Profile Projector"]

    if category == "3d":
        if detail == "non_contact_3d":
            return ["Optical CMM", "Coordinate Measuring Machine", "Video Measuring Machine"]
        if detail == "vision_25d":
            return ["Video Measuring Machine", "Optical CMM", "Coordinate Measuring Machine"]
        return ["Coordinate Measuring Machine", "Optical CMM", "Video Measuring Machine"]

    return base[:3]


def _recommendation_reason(category: str, detail: str | None, frequency: str | None, products: list[str]) -> str:
    if category == "cable":
        if detail == "sample_preparation":
            reason = "For sample preparation, **Cable Slicing Solutions** should be checked first because clean cross-section preparation comes before accurate cable measurement. **Cable Genie** is the next option for measuring insulation thickness, concentricity, and ovality."
        elif detail == "fibre":
            reason = "For fibre/optical cable work, **Fibre Genie** should be checked first. **Cable Genie** can support standard cable cross-section measurement, and **Cable Slicing Solutions** supports sample preparation."
        else:
            reason = "For cable or wire inspection, **Cable Genie** should be checked first for cross-section, insulation thickness, concentricity, and ovality. **Fibre Genie** is useful for fibre cable checks, while **Cable Slicing Solutions** supports clean sample preparation."
        if frequency == "100_inline":
            reason += " For 100% inline inspection, SIPCON should validate the exact production-line setup before final quotation."
        return reason

    if category == "electronics":
        if detail in {"dimensional", "reporting"}:
            return "For PCB dimensional measurement or reporting, **Video Measuring Machine** should be checked first because it is better suited for camera-based dimensional checks and documented reports. **MAXY Digital Microscope** is stronger for visual defects and magnification."
        return "For PCB visual inspection, magnification, solder checks, or surface defects, **MAXY Digital Microscope** should be checked first. If measurement reports are also needed, compare it with **Video Measuring Machine**."

    if category == "tool":
        if detail == "visual_tool_check":
            return "For cutting-tool surface wear or visual documentation, **MAXY Digital Microscope** can be useful. For tool geometry, drills, reamers, and angles, **Tool Inspector** remains the main option."
        return "For cutting tools, **Tool Inspector** should be checked first for drills, end mills, reamers, angles, edges, and tool geometry. **Tool Maker's Microscope** supports detailed optical tool-room checks."

    if category == "parts":
        if frequency == "100_inline":
            return "For 100% inline or production-line inspection, **In-Line Genie** should be checked first. For flexible shop-floor QC, **Part Genie** is useful, and **Video Measuring Machine** supports detailed dimensional measurement."
        return "For small precision parts, **Part Genie** is usually the fastest first option for shop-floor QC. **Video Measuring Machine** supports detailed dimensional measurement and reporting, while **Profile Projector** fits 2D profile checks."

    if category == "spring":
        return "For spring inspection, **Spring Genie** should be checked first for coil count, pitch, diameter, free length, height, and profile tolerance. **Part Genie** can support fast small-part QC where needed."

    if category == "rubber":
        return "For rubber seals, O-rings, gaskets, and profile sections, **Seal Genie** should be checked first. **Profile Projector** or **Camera-Based Profile Projector** can support 2D optical profile comparison."

    if category == "3d":
        if detail == "vision_25d":
            reason = "For 2.5D vision-based inspection, **Video Measuring Machine** should be checked first because it supports camera-based dimensional measurement and reporting. **Optical CMM** is useful for non-contact 3D checks, while **Coordinate Measuring Machine** is better for contact 3D measurement."
        elif detail == "non_contact_3d":
            reason = "For non-contact 3D component measurement, **Optical CMM** should be checked first. **Coordinate Measuring Machine** is the contact 3D option, while **Video Measuring Machine** supports vision-based 2D/2.5D/3D checks."
        elif detail == "contact_3d":
            reason = "For contact 3D component measurement, **Coordinate Measuring Machine** should be checked first. **Optical CMM** supports non-contact 3D checks, while **Video Measuring Machine** supports vision-based 2D/2.5D/3D measurement."
        else:
            reason = "For complex 3D component measurement, **Coordinate Measuring Machine** is the main contact 3D option. **Optical CMM** supports non-contact checks, and **Video Measuring Machine** fits vision-based 2D/2.5D/3D measurement."
        if frequency == "100_inline":
            reason += " For 100% inline inspection, SIPCON should validate the production-line setup before final selection."
        return reason

    return "These are the best-matching SIPCON options for your requirement."


def _recommendation_text(state: WorkflowState, updated: bool = False) -> str:
    assert state.category is not None
    label = CATEGORY_DATA[state.category]["label"]
    products = state.products
    reason = _recommendation_reason(state.category, state.detail, state.frequency, products)
    prefix = "Updated recommendation" if updated else f"Based on your **{label}** requirement"
    product_line = ", ".join(f"**{p}**" for p in products)
    return f"{prefix}, the best SIPCON direction is:\n\n{reason}\n\nRecommended order: {product_line}."


def _ask_category() -> WorkflowResult:
    return WorkflowResult(
        handled=True,
        text="Sure — I’ll shortlist the right SIPCON machine.\n\nChoose the closest product/sample type:",
        buttons=CATEGORY_BUTTONS,
        intent="guided_category",
    )


def _ask_detail(state: WorkflowState) -> WorkflowResult:
    assert state.category is not None
    data = CATEGORY_DATA[state.category]
    state.stage = "await_detail"
    state.pending_action = None
    return WorkflowResult(
        handled=True,
        text=data["detail_question"],
        buttons=data["detail_buttons"],
        intent="guided_detail",
        metadata={"category": state.category},
    )


def _ask_frequency(state: WorkflowState) -> WorkflowResult:
    state.stage = "await_frequency"
    state.pending_action = None
    return WorkflowResult(
        handled=True,
        text="That helps. One more detail will make the recommendation more accurate.\n\nIs this for occasional inspection, daily QC, high-volume production, or inline/100% inspection?",
        buttons=FREQUENCY_BUTTONS,
        intent="guided_frequency",
        metadata={"category": state.category, "detail": state.detail},
    )


def _final_recommendation(state: WorkflowState, updated: bool = False) -> WorkflowResult:
    assert state.category is not None
    state.products = _rank_products(state.category, state.detail, state.frequency)
    state.last_product = state.products[0] if state.products else None
    rec_key = f"{state.category}|{state.detail}|{state.frequency}|{'/'.join(state.products)}"
    state.last_recommendation_key = rec_key
    state.stage = "recommended"
    state.pending_action = None
    return WorkflowResult(
        handled=True,
        text=_recommendation_text(state, updated=updated),
        buttons=POST_RECOMMENDATION_BUTTONS,
        cards=[_card(p) for p in state.products],
        intent="guided_recommendation_updated" if updated else "guided_recommendation",
        metadata={
            "category": state.category,
            "detail": state.detail,
            "frequency": state.frequency,
            "products": state.products,
            "recommendation_key": rec_key,
        },
    )


def _category_uncertainty_result(state: WorkflowState, history: str, message: str) -> WorkflowResult:
    """Handle 'Not Sure' at category stage without looping."""
    state.stage = "await_category"
    count = max(state.repeat_count + 1, _not_sure_count(history, message))

    if count <= 1:
        return WorkflowResult(
            handled=True,
            text=(
                "No problem. Let’s make this easier.\n\n"
                "Instead of selecting a machine category, tell me how you plan to use the machine."
            ),
            buttons=USAGE_BUTTONS,
            intent="category_not_sure_usage",
            metadata={"pending_action": state.pending_action, "not_sure_count": count},
        )

    state.products = GENERAL_RECOMMENDATION_PRODUCTS[:]
    state.stage = "recommended"
    state.last_product = state.products[0]
    return WorkflowResult(
        handled=True,
        text=(
            "No worries. For a general starting point, SIPCON can shortlist flexible machines like "
            "**Video Measuring Machine**, **Part Genie**, or **Profile Projector** depending on your sample size and accuracy need.\n\n"
            "You can share one sample detail/photo, view general machines, or talk to an expert."
        ),
        buttons=["View Specs", "Book a Demo", "Get a Quote", "Talk to Expert", "Start Again"],
        cards=[_card(p) for p in state.products],
        intent="category_not_sure_general_recommendation",
        metadata={"products": state.products, "not_sure_count": count},
    )


def _recommendation_summary_result(state: WorkflowState) -> WorkflowResult:
    products = _active_products(state)
    if not products and state.category:
        products = CATEGORY_DATA[state.category]["products"][:3]
    if not products:
        return _ask_category()

    label = CATEGORY_DATA.get(state.category or "", {}).get("label", "your requirement")
    primary = products[0]
    reason = _recommendation_reason(state.category, state.detail, state.frequency, products) if state.category else (
        f"**{primary}** is the first option to review, then compare it with the other suggested machines based on sample size, accuracy, and reporting needs."
    )

    text = (
        f"For **{label}**, my suggestion is to start with **{primary}**.\n\n"
        f"{reason}\n\n"
        f"Recommended order: " + ", ".join(f"**{p}**" for p in products) + ".\n\n"
        "You can now view specs, compare these models, book a demo, or request a quote."
    )

    return WorkflowResult(
        handled=True,
        text=text,
        buttons=["View Specs", "Compare Models", "Book a Demo", "Get a Quote"],
        cards=[],
        intent="recommendation_summary",
        metadata={
            "category": state.category,
            "detail": state.detail,
            "frequency": state.frequency,
            "products": products,
        },
    )


def _better_guidance_result(state: WorkflowState) -> WorkflowResult:
    """Give useful buying guidance instead of repeating the recommendation lock."""
    products = _active_products(state)
    if not products and state.category:
        products = CATEGORY_DATA[state.category]["products"][:3]
    if not products:
        return _ask_category()

    primary = products[0]
    label = CATEGORY_DATA.get(state.category or "", {}).get("label", "your requirement")
    reason = _recommendation_reason(state.category, state.detail, state.frequency, products) if state.category else (
        f"Start with **{primary}**, then compare it against the other suggested machines based on part size, tolerance, inspection speed, and report needs."
    )

    text = (
        f"For **{label}**, the safest buying direction is to start with **{primary}**.\n\n"
        f"{reason}\n\n"
        "**To choose the final model/configuration, please share one more detail:**\n"
        "- part/sample size or diameter range\n"
        "- required tolerance or accuracy expectation\n"
        "- inspection volume: manual, daily QC, high-volume, or inline\n"
        "- whether you need reports for audit/quality records\n\n"
        "With these details, SIPCON can confirm the exact model, field of view, camera/setup, accessories, and quotation."
    )

    return WorkflowResult(
        handled=True,
        text=text,
        buttons=["View Model Range", "View Accuracy", "Book a Demo", "Talk to Expert"],
        cards=[_card(p) for p in products[:3]],
        intent="better_guidance",
        metadata={
            "category": state.category,
            "detail": state.detail,
            "frequency": state.frequency,
            "products": products,
            "primary": primary,
        },
    )


def _post_recommendation_next_step(state: WorkflowState, note: str | None = None) -> WorkflowResult:
    """Only block stale old-button clicks, not real follow-up questions."""
    products = _active_products(state)
    primary = products[0] if products else "the first recommended machine"
    label = CATEGORY_DATA.get(state.category or "", {}).get("label", "your requirement")

    text = note or (
        f"You already have a recommendation for **{label}**. Start with **{primary}** as the first option.\n\n"
        "You can now view specs, compare models, book a demo, or request a quote."
    )

    return WorkflowResult(
        handled=True,
        text=text,
        buttons=["View Specs", "Compare Models", "Book a Demo", "Get a Quote", "Start Again"],
        cards=[],
        intent="post_recommendation_locked",
        metadata={
            "category": state.category,
            "detail": state.detail,
            "frequency": state.frequency,
            "products": products,
            "pending_action": state.pending_action,
        },
    )


def _compare_text(products: list[str]) -> str:
    selected = _dedupe_buttons(products, limit=3)
    if len(selected) < 2:
        return "Please select at least two SIPCON machines to compare."

    lines = ["Here is a simple comparison:\n"]
    for product in selected:
        info = _product_info(product)
        app = info.get("application") or (info.get("applications") or ["Precision Metrology"])[0]
        desc = info.get("description") or "Precision measurement solution for industrial inspection and quality control."
        lines.append(f"**{product}**\n- Best for: {app}\n- Use when: {desc}")

    if "Video Measuring Machine" in selected and "MAXY Digital Microscope" in selected:
        lines.append(
            "\n**Simple choice:** Choose **Video Measuring Machine** if measurement, dimensions, and reports are important. "
            "Choose **MAXY Digital Microscope** if visual inspection, magnification, and surface checking are the main needs."
        )
    else:
        lines.append("\nFor final selection, SIPCON should confirm your part sample, tolerance requirement, inspection speed, and report format.")

    return "\n\n".join(lines)


# -----------------------------------------------------------------------------
# Router
# -----------------------------------------------------------------------------

class WorkflowRouter:
    """Deterministic state machine for high-confidence button/chat flows."""

    def handle(
        self,
        message: str,
        state: WorkflowState,
        customer_type: str = "new",
        customer_data: dict[str, Any] | None = None,
        history: str = "",
    ) -> WorkflowResult:
        msg = message or ""
        msg_clean = _clean(msg)
        customer_type = customer_type or "new"

        if not msg_clean:
            return WorkflowResult(False)

        # Existing customer: show details for the machine name entered at login.
        # Important: do not detect or display product from model number here.
        if customer_type == "existing" and _is_my_machine_details_request(msg):
            customer_data = customer_data or {}

            machine_name = (
                customer_data.get("machine_name")
                or customer_data.get("machineName")
                or customer_data.get("machine")
                or ""
            )

            detected_machine = _detect_product(machine_name)
            product = detected_machine or machine_name.strip() or "your registered machine"

            if product == "your registered machine":
                return WorkflowResult(
                    handled=True,
                    text=(
                        "I do not have a machine name saved in your login details.\n\n"
                        "Please type your machine name, for example **VMM**, **Part Genie**, "
                        "**Profile Projector**, or **Spring Genie**."
                    ),
                    buttons=["Call Support", "Request Engineer", "Schedule Calibration"],
                    intent="existing_customer_machine_missing",
                    metadata={"machine_name": machine_name},
                )

            state.stage = "recommended"
            state.last_product = product
            state.products = [product]
            state.pending_action = None

            return WorkflowResult(
                handled=True,
                text=_machine_only_details_text(product, machine_name),
                buttons=[
                    f"View Specs {product}",
                    "Schedule Calibration",
                    "Request Engineer",
                    "Order Spare Parts",
                    "Call Support",
                ],
                cards=[],
                intent="existing_customer_machine_details",
                metadata={
                    "machine_name": machine_name,
                    "product": product,
                    "selected_product": product,
                },
            )

        # Existing-customer support buttons like "Call Support", "AMC Renewal",
        # "Request Engineer", etc. should be handled by rag_services.py/support
        # handlers, not by this sales workflow router.
        if customer_type == "existing" and _is_support_button(msg):
            return WorkflowResult(False)

        if state.last_user_message == msg_clean:
            state.repeat_count += 1
        else:
            state.repeat_count = 0
        state.last_user_message = msg_clean

        model, model_product = _detect_model(msg)
        current_product = _detect_product(msg, _active_products(state))
        products_in_message = _extract_products(msg, _active_products(state))
        commercial = _commercial_action(msg)
        specs_requested = _is_specs_request(msg)
        current_frequency = _detect_frequency(msg)
        followup_topic = _detect_followup_topic(msg)

        current_category = _detect_category(msg)

        # If user is answering the current detail question, do not reclassify
        # detail buttons such as "3D Measurement" as a fresh category.
        # Example: Small Precision Parts -> 3D Measurement should stay inside
        # the Small Precision Parts flow, not jump to 3D Components.
        current_state_detail = None
        if state.category and state.stage in {"await_detail", "await_frequency"}:
            current_state_detail = _detect_detail(msg, state.category)
            if state.stage == "await_detail" and current_state_detail:
                current_category = state.category

        if not current_category and state.stage in {"idle", "await_category"} and not state.category:
            current_category = _infer_category_from_detail(msg)

        # Show category menu directly.
        if _is_show_machine_categories_request(msg):
            _reset_state(state, stage="await_category")
            return _ask_category()

        # Full catalogue requests should be handled by chat.py catalogue/card handler.
# Catalogue requests — reset state and pass to LLM/RAG for the answer
        if _is_catalog_request(msg):
            _reset_state(state, stage="idle")
            return WorkflowResult(False)
        sales_flow_active = bool(
            state.stage != "idle"
            or state.category
            or state.products
            or state.pending_action
            or state.last_product
            or current_category
            or current_product
            or products_in_message
            or commercial in {"quote", "demo", "compare", "expert"}
            or specs_requested
            or current_frequency
            or _is_broad_buy_request(msg)
            or _is_catalog_request(msg)
            or followup_topic
        )

        if customer_type == "existing" and not sales_flow_active:
            return WorkflowResult(False)

        # Product model number must be handled before recommendation lock.
        if model:
            product = model_product or current_product or state.last_product
            if product:
                state.last_model = model
                state.last_product = product
                if product not in state.products:
                    state.products = _dedupe_buttons([product] + state.products, limit=3)
                return WorkflowResult(
                    handled=True,
                    text=_product_followup_text(product, "model", model=model),
                    buttons=["Explain Camera", "View FOV", "View Accuracy", "Get Quote", "Book Demo"],
                    cards=[_detail_card(product)],
                    intent="model_details",
                    metadata={"product": product, "model": model, "selected_product": product},
                )

        # Explicit comparison like "VMM and MAXY compare it" must not fall into specs.
        if commercial == "compare" and len(products_in_message) >= 2:
            products = _dedupe_buttons(products_in_message, limit=3)
            state.products = products
            state.last_compared_products = products
            state.stage = "recommended"
            state.pending_action = None
            state.last_product = products[0]
            return WorkflowResult(
                handled=True,
                text=_compare_text(products),
                buttons=[f"View Specs {p}" for p in products[:2]] + ["Get a Quote", "Book a Demo"],
                cards=[_card(p) for p in products],
                intent="compare_explicit_products",
                metadata={"products": products},
            )

        # Product-specific actions/questions.
        if current_product:
            state.last_product = current_product
            if current_product not in state.products:
                state.products = _dedupe_buttons([current_product] + state.products, limit=3)

            wants_buy = bool(BUY_PRODUCT_RE.search(msg_clean))
            if state.pending_action == "quote" or commercial == "quote" or wants_buy:
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text=f"Sure — I’ll open the quotation form for **{current_product}**. Please share the required details so SIPCON can send the right quote.",
                    buttons=["Book a Demo", "View Specs", "Talk to Expert"],
                    form_type="quote",
                    intent="quote_form",
                    metadata={"product": current_product, "selected_product": current_product},
                )

            if state.pending_action == "demo" or commercial == "demo":
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text=f"Great — I’ll open the demo booking form for **{current_product}**. Please share your preferred date, city/location, and contact details.",
                    buttons=["Get a Quote", "View Specs", "Talk to Expert"],
                    form_type="demo",
                    intent="demo_form",
                    metadata={"product": current_product, "selected_product": current_product},
                )

            if state.pending_action == "expert" or commercial == "expert":
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text=f"Sure — I'll open the expert callback form for **{current_product}**. Please share your contact details so SIPCON's team can guide you.",
                    buttons=["Get a Quote", "Book a Demo", "View Specs"],
                    form_type="expert",
                    intent="expert_form",
                    metadata={"product": current_product, "selected_product": current_product},
                )

            if followup_topic:
                return WorkflowResult(
                    handled=True,
                    text=_product_followup_text(current_product, followup_topic, model=state.last_model),
                    buttons=["View Model Range", "View Accuracy", "Get Quote", "Book Demo"],
                    cards=[_detail_card(current_product)],
                    intent=f"product_followup_{followup_topic}",
                    metadata={"product": current_product, "selected_product": current_product, "topic": followup_topic},
                )

            if specs_requested or "read more" in msg_clean or state.pending_action == "specs":
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text=_specs_text(current_product),
                    buttons=["Book a Demo", "Get a Quote"],
                    cards=[_detail_card(current_product)],
                    intent="product_specs",
                    metadata={"product": current_product, "selected_product": current_product},
                )
                
    

            # Plain product name click after recommendation should not automatically
            # dump specs. It may be an old stale "choose specs" button. Show a clean
            # action menu instead, unless the user explicitly asked for specs/demo/quote.
            if state.stage == "recommended":
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text=f"What would you like to do for **{current_product}**?",
                    buttons=[
                        f"View Specs {current_product}",
                        f"Book Demo {current_product}",
                        f"Get Quote {current_product}",
                        f"Talk to Expert {current_product}",
                    ],
                    cards=[],
                    intent="product_action_menu",
                    metadata={"product": current_product, "selected_product": current_product},
                )

            # Outside an active recommendation, a plain product name can safely show specs.
            return WorkflowResult(
                handled=True,
                text=_specs_text(current_product),
                buttons=["Book a Demo", "Get a Quote",],
                cards=[_detail_card(current_product)],
                intent="product_specs",
                metadata={"product": current_product, "selected_product": current_product},
            )

        # Broad recommendation start.
        if _is_broad_buy_request(msg) and not current_category and not commercial and not specs_requested:
            wants_fresh_start = bool(re.search(r"\b(new machine|buy a new|buy new|which suits me|show categories|machine categories|start again)\b", msg_clean))
            wants_current_suggestion = _is_suggestion_request(msg) and not wants_fresh_start

            if state.category and wants_current_suggestion:
                if state.stage == "recommended" and _active_products(state):
                    return _better_guidance_result(state)
                if not state.detail:
                    return _ask_detail(state)
                if not state.frequency:
                    return _ask_frequency(state)
                if not state.products:
                    return _final_recommendation(state)
                return _better_guidance_result(state)

            _reset_state(state, stage="await_category")
            return _ask_category()

        # Not Sure at first category step: never repeat same category message.
        if msg_clean in {"not sure", "❓ not sure", "unsure"} and not state.category:
            return _category_uncertainty_result(state, history, msg)

        # After recommendation, allow real questions first; only then lock stale buttons.
        if state.stage == "recommended":
            active_products = _active_products(state)

            # Start again/change requirement first.
            if _is_other_request(msg):
                _reset_state(state, stage="await_category")
                return _ask_category()

            # New category starts a fresh branch.
            if current_category and current_category != state.category:
                state.category = current_category
                state.detail = _detect_detail(msg, current_category)
                state.frequency = None
                state.products = []
                state.pending_action = None
                state.last_recommendation_key = None
                state.last_product = None
                if state.detail and state.detail != "not_sure":
                    return _ask_frequency(state)
                return _ask_detail(state)

            # Commercial actions must win before model/follow-up locking.
            # This fixes "Compare Models" being treated as "View Model Range",
            # "General Guidance" falling into the lock, and demo/quote getting lost.
            if commercial == "compare":
                products = active_products
                if len(products) >= 2:
                    return WorkflowResult(
                        handled=True,
                        text=_compare_text(products),
                        buttons=[f"View Specs {p}" for p in products[:2]] + ["Get a Quote", "Book a Demo", "Talk to Expert"],
                        cards=[_card(p) for p in products],
                        intent="compare_recommended",
                        metadata={"products": products},
                    )

            if commercial == "quote":
                # Use last_product if set (user just viewed specs for it)
                # otherwise use single product or ask
                preferred = (
                    state.last_product
                    if state.last_product and state.last_product in active_products
                    else (active_products[0] if len(active_products) == 1 else None)
                )
                if preferred:
                    state.last_product = preferred
                    return WorkflowResult(
                        handled=True,
                        text=f"Sure — I'll open the quotation form for **{preferred}**. Please share the required details so SIPCON can send the right quote.",
                        buttons=["Book a Demo", "View Specs", "Talk to Expert"],
                        form_type="quote",
                        intent="quote_form",
                        metadata={"product": preferred, "selected_product": preferred},
                    )
                state.pending_action = "quote"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which recommended machine would you like a quotation for?",
                    buttons=active_products + ["Talk to Expert"],
                    intent="quote_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )
                
                
                
            if commercial == "demo":
                preferred = (
                    state.last_product
                    if state.last_product and state.last_product in active_products
                    else (active_products[0] if len(active_products) == 1 else None)
                )
                if preferred:
                    state.last_product = preferred
                    return WorkflowResult(
                        handled=True,
                        text=f"Great — I'll open the demo booking form for **{preferred}**. Please share your preferred date, city/location, and contact details.",
                        buttons=["Get a Quote", "View Specs", "Talk to Expert"],
                        form_type="demo",
                        intent="demo_form",
                        metadata={"product": preferred, "selected_product": preferred},
                    )
                state.pending_action = "demo"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which recommended machine would you like to book a demo for?",
                    buttons=active_products + ["Talk to Expert"],
                    intent="demo_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )

            if commercial == "expert" or (
                state.pending_action == "expert"
                and msg_clean in {"general guidance", "general", "guidance"}
            ):
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text="Sure — I'll open the expert callback form. Please share your contact details so SIPCON's team can guide you properly.",
                    buttons=["Get a Quote", "Book a Demo", "View Specs"],
                    form_type="expert",
                    intent="expert_form",
                    metadata={"products": active_products},
                )

            if specs_requested:
                if active_products:
                    state.pending_action = "specs"
                    return WorkflowResult(
                        handled=True,
                        text="Sure — which recommended machine specifications would you like to view?\n\nPlease select one option below.",
                        buttons=active_products,
                        intent="specs_choose_product",
                        metadata={"products": active_products, "pending_action": state.pending_action},
                    )

            # Buying guidance should be useful, not the generic lock response.
            if _is_suggestion_request(msg):
                return _better_guidance_result(state)

            # Natural follow-up like "explain about camera" should answer using last/primary product.
            if followup_topic and active_products:
                product = state.last_product or active_products[0]
                return WorkflowResult(
                    handled=True,
                    text=_product_followup_text(product, followup_topic, model=state.last_model),
                    buttons=["View Model Range", "View Accuracy", "Get Quote", "Book Demo"],
                    cards=[_detail_card(product)],
                    intent=f"post_recommendation_followup_{followup_topic}",
                    metadata={"product": product, "selected_product": product, "topic": followup_topic},
                )

            # Only old repeated detail/frequency buttons should be locked.
            if current_frequency:
                if current_frequency != state.frequency:
                    state.frequency = current_frequency
                    note = (
                        f"I updated the usage need to **{msg.strip()}**.\n\n"
                        "Which machine would you like to explore next?"
                    )
                else:
                    note = (
                        f"I have already applied **{msg.strip()}** to this recommendation.\n\n"
                        "Which machine would you like to explore next?"
                    )
                return _post_recommendation_next_step(state, note)

            if state.category:
                locked_detail = _detect_detail(msg, state.category)
                if locked_detail:
                    if locked_detail != "not_sure":
                        state.detail = locked_detail
                        note = (
                            f"I updated the inspection need to **{msg.strip()}**.\n\n"
                            "Which machine would you like to explore next?"
                        )
                    else:
                        primary = active_products[0] if active_products else "the first recommended machine"
                        note = (
                            f"No problem. Based on your earlier answers, start with **{primary}** as the first option.\n\n"
                            "Would you like specs, demo, quote, or expert guidance?"
                        )
                    return _post_recommendation_next_step(state, note)

            # Loose text after recommendation should not always be blocked.
            # If it looks like a real explanation query, answer with the primary product.
            if _is_followup_detail_question(msg) and active_products:
                product = state.last_product or active_products[0]
                return WorkflowResult(
                    handled=True,
                    text=_product_followup_text(product, followup_topic or "general", model=state.last_model),
                    buttons=["View Model Range", "View Accuracy", "Get Quote", "Book Demo"],
                    cards=[_detail_card(product)],
                    intent="post_recommendation_general_followup",
                    metadata={"product": product, "selected_product": product},
                )

            # Otherwise keep the user in action flow.
     # Only lock genuine old-button clicks, not real questions or catalogue requests.
            if not current_category and not _is_catalog_request(msg):
                word_count = len(msg_clean.split())
                looks_like_question = any(
                    kw in msg_clean for kw in [
                        '?', 'how', 'what', 'why', 'when', 'where', 'which',
                        'tell', 'show', 'explain', 'all', 'machine', 'product',
                        'catalogue', 'catalog', 'range', 'hi', 'hello', 'hey',
                    ]
                )
                # Short single-word or emoji button clicks get locked
                # Real questions (4+ words or question keywords) pass through
                if word_count <= 3 and not looks_like_question:
                    return _post_recommendation_next_step(state)
            # Fall through to LLM/RAG for everything else

        # Category selection.
        if current_category:
            if current_category != state.category:
                state.category = current_category
                state.detail = None
                state.frequency = None
                state.products = []
                state.pending_action = None
                state.last_recommendation_key = None
                state.last_product = None

                inferred_detail = _detect_detail(msg, current_category)
                if inferred_detail and inferred_detail != "not_sure" and _detect_category(msg) is None:
                    state.detail = inferred_detail
                    return _ask_frequency(state)
                return _ask_detail(state)

            category_label_clean = _clean(CATEGORY_DATA[current_category]["label"])
            is_reclicked_category_label = msg_clean == category_label_clean
            active_detail = None if is_reclicked_category_label else _detect_detail(msg, state.category)

            if active_detail:
                if active_detail == "not_sure":
                    state.detail = "general"
                    return _ask_frequency(state)
                state.detail = active_detail
                if state.frequency:
                    return _final_recommendation(state, updated=True)
                return _ask_frequency(state)

            if not state.detail:
                return _ask_detail(state)
            if not state.frequency:
                return _ask_frequency(state)

            return WorkflowResult(
                handled=True,
                text=f"You are already in the **{CATEGORY_DATA[current_category]['label']}** flow. You can update the inspection need, view specs, compare models, book a demo, or request a quote.",
                buttons=POST_RECOMMENDATION_BUTTONS,
                intent="same_category_continue",
                metadata={"category": current_category, "products": state.products},
            )

        # Generic actions outside recommendation.
        active_products = _active_products(state)

        if specs_requested:
            if active_products:
                state.pending_action = "specs"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which machine specifications would you like to view?",
                    buttons=active_products,
                    intent="specs_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )
            return WorkflowResult(
                handled=True,
                text="Sure — which SIPCON machine specifications would you like to view?\n\nPlease type the machine name or choose a category first.",
                buttons=CATEGORY_BUTTONS,
                intent="specs_need_context",
            )

        if commercial == "quote":
            if active_products:
                state.pending_action = "quote"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which machine would you like a quotation for?",
                    buttons=active_products + ["Talk to Expert"],
                    intent="quote_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )
            state.pending_action = "quote"
            return WorkflowResult(
                handled=True,
                text="Sure — first tell me what you want to inspect so I can attach the right machine to the quotation request.",
                buttons=CATEGORY_EXAMPLE_BUTTONS,
                intent="quote_need_context",
                metadata={"pending_action": state.pending_action},
            )

        if commercial == "demo":
            if active_products:
                state.pending_action = "demo"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which machine would you like to book a demo for?",
                    buttons=active_products + ["Talk to Expert"],
                    intent="demo_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )
            state.pending_action = "demo"
            return WorkflowResult(
                handled=True,
                text="Sure — first tell me what you want to inspect so I can suggest the right machine for the demo.",
                buttons=CATEGORY_EXAMPLE_BUTTONS,
                intent="demo_need_context",
                metadata={"pending_action": state.pending_action},
            )

        if commercial == "compare":
            if len(active_products) >= 2:
                return WorkflowResult(
                    handled=True,
                    text=_compare_text(active_products),
                    buttons=[f"View Specs {p}" for p in active_products[:2]] + ["Get a Quote", "Book a Demo"],
                    cards=[_card(p) for p in active_products],
                    intent="compare_active_products",
                    metadata={"products": active_products},
                )

            if state.category:
                state.products = _rank_products(state.category, state.detail or "general", state.frequency)
                state.last_product = state.products[0] if state.products else None
                return WorkflowResult(
                    handled=True,
                    text=_compare_text(state.products),
                    buttons=["View Specs", "Book a Demo", "Get a Quote"],
                    cards=[_card(p) for p in state.products],
                    intent="compare_category_recommended",
                    metadata={
                        "category": state.category,
                        "detail": state.detail,
                        "frequency": state.frequency,
                        "products": state.products,
                    },
                )

            return WorkflowResult(
                handled=True,
                text="Tell me your inspection requirement first, then I can compare the most relevant SIPCON options.",
                buttons=CATEGORY_BUTTONS,
                intent="compare_need_context",
            )

        if commercial == "expert":
            # Already waiting for product selection: "General Guidance" or a second
            # "Talk to Expert" click must open the form, never loop back to the same question.
            if state.pending_action == "expert":
                state.pending_action = None
                return WorkflowResult(
                    handled=True,
                    text="Sure — I'll open the expert callback form. Please share your contact details so SIPCON's team can guide you.",
                    buttons=["Get a Quote", "Book a Demo", "View Specs"],
                    form_type="expert",
                    intent="expert_form",
                    metadata={"products": active_products},
                )
            if active_products:
                state.pending_action = "expert"
                return WorkflowResult(
                    handled=True,
                    text="Sure — which machine should SIPCON's expert guide you on?",
                    buttons=active_products + ["General Guidance"],
                    intent="expert_choose_product",
                    metadata={"products": active_products, "pending_action": state.pending_action},
                )
            return WorkflowResult(
                handled=True,
                text=(
                    "Sure — SIPCON’s team can guide you with the right machine selection.\n\n"
                    "Phone / WhatsApp: 07942660228\n"
                    "Please share your contact details in the callback form so the team can follow up properly."
                ),
                buttons=["Get a Quote", "Book a Demo", "View Specs"],
                form_type="expert",
                intent="talk_to_expert",
                metadata={"products": active_products},
            )

        # Detail/frequency progression.
        if state.category:
            detail = _detect_detail(msg, state.category)
            if detail:
                if detail == "not_sure":
                    if state.stage == "await_detail":
                        state.detail = "general"
                        return _ask_frequency(state)
                    if state.stage == "await_frequency":
                        state.frequency = "not_sure"
                        return _final_recommendation(state)

                state.detail = detail
                if state.frequency:
                    return _final_recommendation(state, updated=False)
                return _ask_frequency(state)

            if current_frequency:
                state.frequency = current_frequency
                if not state.detail:
                    state.detail = "general"
                return _final_recommendation(state, updated=False)

        if current_frequency and state.products:
            state.frequency = current_frequency
            return _post_recommendation_next_step(
                state,
                f"I updated the usage need to **{message.strip()}**.\n\nWhich machine would you like to explore next?",
            )

        if not state.category:
            natural_category = _detect_category(msg)
            if natural_category:
                state.category = natural_category
                return _ask_detail(state)

        return WorkflowResult(False)
workflow_router = WorkflowRouter()