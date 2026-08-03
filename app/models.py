"""Pydantic models and SIPCON product index for API request/response payloads.

This file is intentionally dependency-light because it is imported by many backend
modules: chat routing, RAG services, lead capture, and frontend card generation.
Keep product names stable because frontend card actions and workflow routing depend
on these exact display names.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Core chat API models
# ---------------------------------------------------------------------------

class CustomerData(BaseModel):
    """Customer context sent by the frontend over WebSocket."""

    name: Optional[str] = ""
    company_name: Optional[str] = ""
    machine_name: Optional[str] = ""
    model_number: Optional[str] = ""
    email: Optional[str] = ""
    phone_number: Optional[str] = ""
    customer_type: Optional[str] = "new"


class ChatRequest(BaseModel):
    """Incoming chat message for REST/WebSocket-compatible handlers."""

    message: str = Field(..., min_length=1, max_length=8000)
    conversation_id: Optional[str] = None
    customer_type: Optional[str] = "new"
    customer_data: Optional[CustomerData | Dict[str, Any]] = None
    client_message_id: Optional[str | float | int] = None


class ChatResponse(BaseModel):
    """Response with answer, UI buttons/cards, and optional sources."""

    answer: str
    sources: List[dict] = Field(default_factory=list)
    conversation_id: Optional[str] = None
    suggested_replies: List[dict] = Field(default_factory=list)
    cards: List[dict] = Field(default_factory=list)
    intent: Optional[str] = None
    form_type: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentMeta(BaseModel):
    """Metadata for an indexed document."""

    id: str
    filename: str
    content_type: Optional[str] = None


class VoiceRequest(BaseModel):
    """Payload for requesting text-to-speech conversion."""

    text: str = Field(..., min_length=1, max_length=5000)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    database: str = "unknown"
    embedding_provider: str = "unknown"
    chunks_indexed: int = 0


# ---------------------------------------------------------------------------
# SIPCON agentic models
# ---------------------------------------------------------------------------

class IntentClassification(BaseModel):
    intent: str
    confidence: float = 0.0


class ExtractedEntities(BaseModel):
    name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    use_case: Optional[str] = None
    product_name: Optional[str] = None
    machine_name: Optional[str] = None
    model_number: Optional[str] = None
    location: Optional[str] = None
    email: Optional[str] = None
    phone_number: Optional[str] = None


class ProductButton(BaseModel):
    label: str
    action: str


class ProductCardModel(BaseModel):
    name: str
    application: str = "Precision Metrology"
    benefit: str = "Precision measurement solution for industrial inspection and quality control."
    buttons: List[ProductButton] = Field(default_factory=list)


class LeadCaptureRequest(BaseModel):
    session_id: Optional[str] = None
    name: str
    email: str
    mobile: Optional[str] = None
    phone: Optional[str] = None
    company: Optional[str] = None
    product_interest: Optional[str] = None
    selected_machine: Optional[str] = None
    form_type: Optional[str] = None
    message: Optional[str] = None


# ---------------------------------------------------------------------------
# Product index
# ---------------------------------------------------------------------------

_PRODUCT_INFO: Dict[str, Dict[str, Any]] = {
    "Profile Projector": {
        "keywords": [
            "profile projector", "profile-projector", "profile projection", "optical comparator",
            "comparator", "bench top", "floor model", "spn", "spn-", "sv", "sv-", "svs",
            "svs-", "sh", "sh-", "svi-ch", "spv", "2d profile", "shadow graph",
            "thread profile", "gear profile"
        ],
        "description": "Optical measurement system that projects a magnified silhouette of a part onto a screen for 2D inspection. Ideal for complex profiles, threads, and small components.",
        "applications": [
            "2D measurement of complex profiles",
            "Thread and gear inspection",
            "Small precision parts",
            "Template and gauge verification",
        ],
    },
    "Camera-Based Profile Projector": {
        "keywords": [
            "camera-based", "camera based", "camera-based profile", "camera based profile",
            "cbpp", "svi-cbpp", "camera projector", "digital profile projector",
            "camera profile projector"
        ],
        "description": "Combines optical projection with a digital camera and monitor display, replacing the traditional screen for easier measurement and documentation.",
        "applications": [
            "2D measurement with digital display",
            "Quality documentation with camera",
            "Reduced operator eye strain",
        ],
    },
    "Video Measuring Machine": {
        "keywords": [
            "video measuring machine", "video measuring", "vmm", "vision measuring",
            "vision measurement", "vision system", "svi-img", "svi-3d-cnc", "svi-trz",
            "svi-tr-", "svi-fov", "img-3d", "img-m3", "svi-3d", "2.5d",
            "2d measurement", "3d vision", "pcb dimensional", "camera based measurement"
        ],
        "description": "CNC vision system with camera and software auto-measurement tools. Supports 2D, 2.5D, and 3D measurement with minimal operator skill required.",
        "applications": [
            "Automated 2D/2.5D/3D measurement",
            "Complex PCB and electronic parts",
            "High-volume quality inspection",
            "Precision mold and die measurement",
        ],
    },
    "Coordinate Measuring Machine": {
        "keywords": [
            "coordinate measuring machine", "coordinate measuring", "cmm", "svi-cmm",
            "svi-cmm-575", "svi-cmm-8106", "svi-cmm-10128", "contact cmm",
            "touch probe", "3d contact", "coordinate measurement"
        ],
        "description": "High-precision contact measurement system using a touch probe for accurate 3D dimensional inspection of complex geometries.",
        "applications": [
            "3D dimensional inspection",
            "Complex part geometry",
            "Automotive and aerospace components",
            "Precision mold verification",
        ],
    },
    "Optical CMM": {
        "keywords": [
            "optical cmm", "ocmm", "svi-ocmm", "svi-ocmm-442", "svi-ocmm-662",
            "optical coordinate", "non-contact cmm", "non contact cmm", "optical coordinate measuring"
        ],
        "description": "Non-contact optical 3D measurement combining the accuracy of CMM with the speed of optical scanning for complex free-form surfaces.",
        "applications": [
            "Free-form surface measurement",
            "Non-contact 3D inspection",
            "Complex curved parts",
        ],
    },
    "Part Genie": {
        "keywords": [
            "part genie", "part-genie", "partgenie", "svi-pg", "svi-pg-15", "svi-pg-25",
            "svi-pg-35", "one-click", "one click", "one click vision", "shop floor",
            "fast qc", "small precision part", "fastener", "gear", "shaft"
        ],
        "description": "One-click automated vision measuring system. Simply place the part and press a button for instant measurement results with zero operator skill required.",
        "applications": [
            "Quick shop-floor measurement",
            "Production line inspection",
            "Small precision parts",
            "High-throughput quality control",
        ],
    },
    "Moving Part Genie": {
        "keywords": [
            "moving part genie", "moving-part-genie", "moving parts", "mpg", "svi-mpg",
            "moving inspection", "conveyor measurement"
        ],
        "description": "Automated vision system for measuring moving parts on a conveyor or production line without stopping the process.",
        "applications": [
            "In-line production measurement",
            "Moving part inspection",
            "Continuous quality monitoring",
        ],
    },
    "In-Line Genie": {
        "keywords": [
            "in-line genie", "in line genie", "in-line-genie", "inline genie", "svi-ilg",
            "in-line inspection", "inline inspection", "ilg", "100% inline", "100 percent inline",
            "continuous inspection"
        ],
        "description": "Automated in-line inspection system for continuous quality monitoring during manufacturing.",
        "applications": [
            "Production line inspection",
            "Automated quality control",
            "Real-time defect detection",
        ],
    },
    "Die Genie 3D": {
        "keywords": [
            "die genie", "die-genie", "die genie 3d", "die-genie-3d", "svi-dg",
            "die measurement", "3d die", "progressive die", "tooling inspection"
        ],
        "description": "Specialized 3D measurement system for progressive dies and tooling inspection.",
        "applications": [
            "Progressive die inspection",
            "3D tooling measurement",
            "Die maintenance and verification",
        ],
    },
    "Spring Genie": {
        "keywords": [
            "spring genie", "spring-genie", "sprint genie", "sprint-genie",
            "spring measurement", "spring measuring", "svi-pq", "svi-pq-16", "svi-pq-36",
            "svi-pq-64", "svi-pq-80", "svi-pq-120", "svi-pq-144", "coil count", "spring pitch",
            "free length", "compression spring", "tension spring", "torsion spring"
        ],
        "description": "Automated optical inspection system for fast dimensional measurement of springs including coil count, pitch, diameter, height, and profile tolerance.",
        "applications": [
            "Spring dimensional inspection",
            "Coil count verification",
            "Compression and tension spring measurement",
        ],
    },
    "Cable Genie": {
        "keywords": [
            "cable genie", "cable-genie", "svi-cg", "svi-cg-150", "svi-cg-300",
            "cable measurement", "cable measuring", "cable cross section", "cross-section cable",
            "cross section", "insulation thickness", "concentricity", "ovality", "wire cable",
            "wire measurement", "cable/wire"
        ],
        "description": "Specialized measurement system for cable cross-section analysis, including insulation thickness, concentricity, and ovality.",
        "applications": [
            "Cable cross-section measurement",
            "Insulation thickness analysis",
            "Concentricity and ovality check",
        ],
    },
    "Seal Genie": {
        "keywords": [
            "seal genie", "seal-genie", "svi-seg", "svi-sg", "svi-sg-64", "svi-sg-80", "rubber seal", "rubber seals",
            "o-ring", "oring", "o ring", "seal measurement", "gasket", "rubber profile",
            "door seal", "windshield profile", "extrusion profile", "cross section seal"
        ],
        "description": "Automated measurement system for rubber seals and O-rings, providing cross-sectional analysis with high precision.",
        "applications": [
            "Rubber seal inspection",
            "O-ring measurement",
            "Cross-sectional analysis",
            "Gasket verification",
        ],
    },
    "Tool Maker's Microscope": {
        "keywords": [
            "tool maker", "tool-maker", "toolmakers", "tool maker microscope",
            "tool maker's microscope", "toolmakers microscope", "tmm", "svi-tmm",
            "thread gauge", "template verification", "tool room microscope"
        ],
        "description": "Versatile optical measurement instrument for precision inspection of threads, gears, templates, and small components.",
        "applications": [
            "Thread gauge inspection",
            "Tool and cutter measurement",
            "Template verification",
        ],
    },
    "Tool Inspector": {
        "keywords": [
            "tool inspector", "tool-inspector", "svi-ti", "cutting tool", "cutting tools",
            "drill", "drills", "end mill", "end mills", "reamer", "reamers", "cutter",
            "tool geometry", "tool angle", "tool edge", "edge inspection"
        ],
        "description": "Compact optical measurement system for quick inspection of cutting tools and small precision components.",
        "applications": [
            "Cutting tool inspection",
            "Quick shop-floor checks",
            "Tool geometry verification",
        ],
    },
    "Table Top Magnifier": {
        "keywords": [
            "table top magnifier", "table-top magnifier", "magnifier", "table-top",
            "table top", "svi-ttm", "visual magnifier", "desktop magnifier"
        ],
        "description": "Compact desktop magnification system for visual inspection of small components and surface defects.",
        "applications": [
            "Visual surface inspection",
            "Small component examination",
            "Quality spot checks",
        ],
    },
    "MAXY Digital Microscope": {
        "keywords": [
            "maxy", "digital microscope", "maxy-digital", "maxy digital microscope",
            "microscope", "pcb inspection", "surface defect", "surface defects",
            "solder inspection", "magnification", "micro feature", "documentation"
        ],
        "description": "Digital microscope for high-magnification inspection and documentation of small features and surface details.",
        "applications": [
            "Surface defect analysis",
            "Micro-feature inspection",
            "Documentation and reporting",
        ],
    },
    "Dittomix": {
        "keywords": [
            "dittomix", "replica", "dittometer", "replica material", "surface impression",
            "hard to reach area"
        ],
        "description": "Replica material and measurement accessory for creating surface impressions of hard-to-reach areas.",
        "applications": [
            "Surface roughness replication",
            "Hard-to-reach area inspection",
        ],
    },
    "Cable Testing Portfolio": {
        "keywords": [
            "cable testing", "cable test", "testing portfolio", "cable tester",
            "electrical testing", "mechanical cable test", "cable performance"
        ],
        "description": "Complete portfolio of cable testing solutions for electrical and mechanical performance verification.",
        "applications": [
            "Cable performance testing",
            "Electrical property verification",
            "Mechanical strength testing",
        ],
    },
    "Cable Slicing Solutions": {
        "keywords": [
            "cable slicing", "cable-slicing", "cable slicing solutions", "cable slicing machine",
            "slicing machine", "cable prep", "cable preparation", "sample preparation",
            "sample prep", "cross section slicing", "sample cutting", "cable cutting"
        ],
        "description": "Precision cable cutting and preparation system for creating clean cross-section samples for measurement.",
        "applications": [
            "Cable sample preparation",
            "Cross-section cutting",
            "Insulation analysis prep",
        ],
    },
    "Fibre Genie": {
        "keywords": [
            "fibre genie", "fiber genie", "fibre-cable", "fiber-cable", "optical fiber",
            "optical fibre", "fibre measurement", "fiber measurement", "xlpe", "fibre cable",
            "fiber cable", "colour percentage", "color percentage"
        ],
        "description": "Measurement system for optical fiber cables, including XLPE layer thickness and color percentage analysis.",
        "applications": [
            "Fiber cable measurement",
            "XLPE thickness analysis",
            "Color percentage measurement",
        ],
    },
}


_PRODUCT_ALIASES = {
    "vmm": "Video Measuring Machine",
    "video measuring": "Video Measuring Machine",
    "video measuring machine": "Video Measuring Machine",
    "vision measuring": "Video Measuring Machine",
    "cmm": "Coordinate Measuring Machine",
    "coordinate measuring": "Coordinate Measuring Machine",
    "coordinate measuring machine": "Coordinate Measuring Machine",
    "ocmm": "Optical CMM",
    "optical cmm": "Optical CMM",
    "cbpp": "Camera-Based Profile Projector",
    "camera based profile projector": "Camera-Based Profile Projector",
    "camera-based profile projector": "Camera-Based Profile Projector",
    "profile projector": "Profile Projector",
    "part genie": "Part Genie",
    "moving part genie": "Moving Part Genie",
    "in-line genie": "In-Line Genie",
    "inline genie": "In-Line Genie",
    "spring genie": "Spring Genie",
    "sprint genie": "Spring Genie",
    "seal genie": "Seal Genie",
    "tool inspector": "Tool Inspector",
    "tool maker": "Tool Maker's Microscope",
    "tool maker microscope": "Tool Maker's Microscope",
    "tool maker's microscope": "Tool Maker's Microscope",
    "maxy": "MAXY Digital Microscope",
    "digital microscope": "MAXY Digital Microscope",
    "dittomix": "Dittomix",
    "die genie": "Die Genie 3D",
    "die genie 3d": "Die Genie 3D",
    "cable genie": "Cable Genie",
    "fibre genie": "Fibre Genie",
    "fiber genie": "Fibre Genie",
    "cable slicing": "Cable Slicing Solutions",
    "cable slicing machine": "Cable Slicing Solutions",
    "cable testing": "Cable Testing Portfolio",
    # Common model-series aliases. Keep these before keyword fallback so model clicks
    # like SVI-PQ-36 do not get routed to the wrong product.
    "svi-pq": "Spring Genie",
    "svi-pq-16": "Spring Genie",
    "svi-pq-36": "Spring Genie",
    "svi-pq-64": "Spring Genie",
    "svi-pq-80": "Spring Genie",
    "svi-pq-120": "Spring Genie",
    "svi-pq-144": "Spring Genie",
    "svi-sg": "Seal Genie",
    "svi-sg-64": "Seal Genie",
    "svi-sg-80": "Seal Genie",
    "svi-img": "Video Measuring Machine",
    "svi-img-3d": "Video Measuring Machine",
    "svi-img-m3": "Video Measuring Machine",
    "svi-3d-cnc": "Video Measuring Machine",
    "svi-trz": "Video Measuring Machine",
    "svi-cmm": "Coordinate Measuring Machine",
    "svi-ocmm": "Optical CMM",
    "svi-pg": "Part Genie",
    "svi-ilg": "In-Line Genie",
    "svi-ti": "Tool Inspector",
    "svi-tmm": "Tool Maker's Microscope",
    "svi-cg": "Cable Genie",
    "svi-cg-150": "Cable Genie",
    "svi-cg-300": "Cable Genie",
}


# Model number → product map. This is intentionally explicit to stop product
# leakage during specs/questions. Example: SVI-PQ-36 must always mean Spring Genie;
# SVI-SG-64 must always mean Seal Genie.
_MODEL_TO_PRODUCT: Dict[str, str] = {
    "svi-pq": "Spring Genie",
    "svi-pq-16": "Spring Genie",
    "svi-pq-36": "Spring Genie",
    "svi-pq-64": "Spring Genie",
    "svi-pq-80": "Spring Genie",
    "svi-pq-120": "Spring Genie",
    "svi-pq-144": "Spring Genie",
    "svi-sg": "Seal Genie",
    "svi-sg-64": "Seal Genie",
    "svi-sg-80": "Seal Genie",
    "svi-cg": "Cable Genie",
    "svi-cg-150": "Cable Genie",
    "svi-cg-300": "Cable Genie",
    "svi-img": "Video Measuring Machine",
    "svi-img-3d": "Video Measuring Machine",
    "svi-img-m3": "Video Measuring Machine",
    "svi-3d-cnc": "Video Measuring Machine",
    "svi-trz": "Video Measuring Machine",
    "svi-cmm": "Coordinate Measuring Machine",
    "svi-cmm-575": "Coordinate Measuring Machine",
    "svi-cmm-8106": "Coordinate Measuring Machine",
    "svi-cmm-10128": "Coordinate Measuring Machine",
    "svi-ocmm": "Optical CMM",
    "svi-ocmm-442": "Optical CMM",
    "svi-ocmm-662": "Optical CMM",
    "svi-pg": "Part Genie",
    "svi-pg-15": "Part Genie",
    "svi-pg-25": "Part Genie",
    "svi-pg-35": "Part Genie",
    "svi-ilg": "In-Line Genie",
    "svi-ti": "Tool Inspector",
    "svi-tmm": "Tool Maker's Microscope",
}

# Common comparison aliases used by free-text commands such as
# "vmm and maxy compare it".
_COMPARISON_ALIASES: Dict[str, str] = {
    **_PRODUCT_ALIASES,
    **_MODEL_TO_PRODUCT,
}


# ---------------------------------------------------------------------------
# Product helper functions
# ---------------------------------------------------------------------------

def _clean_product_text(value: str) -> str:
    cleaned = str(value or "").lower()
    cleaned = re.sub(r"[^\w\s/.-]", " ", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"[-_/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def get_product_info(product_name: str) -> Dict[str, Any]:
    """Return product metadata or an empty dict when unknown."""

    return _PRODUCT_INFO.get(product_name, {})


def get_product_names() -> List[str]:
    """Return stable product display names in insertion order."""

    return list(_PRODUCT_INFO.keys())


def _model_lookup_from_cleaned(cleaned: str) -> Optional[str]:
    """Return the product for a detected model number or model series."""

    if not cleaned:
        return None

    # Exact model/series match first.
    for model, product_name in sorted(_MODEL_TO_PRODUCT.items(), key=lambda x: len(x[0]), reverse=True):
        model_clean = _clean_product_text(model)
        if model_clean and re.search(r"\b" + re.escape(model_clean) + r"\b", cleaned):
            return product_name

    # Generic SVI model-series fallback.
    if re.search(r"\bsvi\s+pq(?:\s+\d+)?\b", cleaned):
        return "Spring Genie"
    if re.search(r"\bsvi\s+sg(?:\s+\d+)?\b", cleaned):
        return "Seal Genie"
    if re.search(r"\bsvi\s+img(?:\s+\w+)?\b|\bimg\s+3d\b|\bimg\s+m3\b", cleaned):
        return "Video Measuring Machine"
    if re.search(r"\bsvi\s+cmm(?:\s+\d+)?\b", cleaned):
        return "Coordinate Measuring Machine"
    if re.search(r"\bsvi\s+ocmm(?:\s+\d+)?\b", cleaned):
        return "Optical CMM"
    if re.search(r"\bsvi\s+pg(?:\s+\d+)?\b", cleaned):
        return "Part Genie"
    if re.search(r"\bsvi\s+cg(?:\s+\d+)?\b", cleaned):
        return "Cable Genie"
    return None


def find_product_name(text: str) -> Optional[str]:
    """Detect one SIPCON product from a user message, action, model, or file title.

    Priority order is strict:
    1. Model number / model series, e.g. SVI-PQ-36 → Spring Genie.
    2. Direct aliases, e.g. VMM → Video Measuring Machine.
    3. Exact product display names.
    4. Product keywords.

    This prevents leakage such as Spring Genie specs pulling Seal Genie because
    of similar "Genie" or SVI-style terms.
    """

    cleaned = _clean_product_text(text)
    if not cleaned:
        return None

    model_product = _model_lookup_from_cleaned(cleaned)
    if model_product:
        return model_product

    # Alias match. Prefer longer aliases so "tool maker microscope" beats "tool maker".
    for alias, product_name in sorted(_PRODUCT_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        alias_clean = _clean_product_text(alias)
        if alias_clean and re.search(r"\b" + re.escape(alias_clean) + r"\b", cleaned):
            if product_name in _PRODUCT_INFO:
                return product_name

    # Exact display names.
    for product_name in sorted(_PRODUCT_INFO.keys(), key=len, reverse=True):
        product_clean = _clean_product_text(product_name)
        if product_clean and re.search(r"\b" + re.escape(product_clean) + r"\b", cleaned):
            return product_name

    # Keywords. Skip very short/generic keywords to reduce accidental matches.
    for product_name, info in _PRODUCT_INFO.items():
        for keyword in info.get("keywords", []):
            keyword_clean = _clean_product_text(keyword)
            if len(keyword_clean) < 3:
                continue
            if keyword_clean in {"sv", "sp", "sh"}:
                continue
            if keyword_clean and re.search(r"\b" + re.escape(keyword_clean) + r"\b", cleaned):
                return product_name

    return None


def find_product_names(text: str, limit: int = 4) -> List[str]:
    """Detect multiple products from a message, preserving message order.

    Useful for comparisons like "vmm and maxy compare it".
    """

    cleaned = _clean_product_text(text)
    if not cleaned:
        return []

    matches: List[tuple[int, str]] = []

    def add_match(alias_text: str, product_name: str) -> None:
        alias_clean = _clean_product_text(alias_text)
        if not alias_clean or product_name not in _PRODUCT_INFO:
            return
        m = re.search(r"\b" + re.escape(alias_clean) + r"\b", cleaned)
        if m:
            matches.append((m.start(), product_name))

    for model, product_name in _MODEL_TO_PRODUCT.items():
        add_match(model, product_name)
    for alias, product_name in _COMPARISON_ALIASES.items():
        add_match(alias, product_name)
    for product_name in _PRODUCT_INFO:
        add_match(product_name, product_name)

    matches.sort(key=lambda item: item[0])
    products: List[str] = []
    seen = set()
    for _, product_name in matches:
        if product_name not in seen:
            products.append(product_name)
            seen.add(product_name)
        if len(products) >= limit:
            break
    return products


def get_product_from_model(model_number: str) -> Optional[str]:
    """Return product name from a model number/series, if known."""

    return _model_lookup_from_cleaned(_clean_product_text(model_number))


def is_known_model_number(value: str) -> bool:
    """Return True if the text contains a recognized SIPCON model number/series."""

    return bool(get_product_from_model(value))

def product_buttons(product_name: str) -> List[dict]:
    """Machine-specific card actions used by React ProductCard."""

    return [
        {
            "label": "📊 View Specs",
            "action": f"Tell me the full specifications of {product_name}",
        },
        {
            "label": "🎯 Book Demo",
            "action": f"I want to book a demo for {product_name}",
        },
        {
            "label": "💰 Get Quote",
            "action": f"I want a quote for {product_name}",
        },
    ]


def build_product_card(product_name: str) -> dict:
    """Build a normalized frontend product card from the product index."""

    info = get_product_info(product_name)
    applications = info.get("applications") or ["Precision Metrology"]
    description = info.get("description") or (
        "Precision measurement solution for industrial inspection and quality control."
    )

    return {
        "name": product_name,
        "application": applications[0],
        "benefit": description,
        "buttons": product_buttons(product_name),
    }