"""
sipcon_prompts.py — aggregates all prompt constants into one importable module.
Place this file at: app/Prompts/sipcon_prompts.py

This file stores shared prompt imports and all button sets used by rag_services.py
and the frontend. It is the single source of truth for button labels.

The strict new-customer workflow is controlled by:
    app/services/workflow_router.py

Do not duplicate category → detail → frequency workflow logic inside prompts.
"""

from app.Prompts.main_prompt import MAIN_PROMPT
from app.Prompts.existing_customer_prompt import EXISTING_CUSTOMER_PROMPT
from app.Prompts.new_customer_prompt import NEW_CUSTOMER_PROMPT


# ---------------------------------------------------------------------------
# Shared sales/product buttons
# ---------------------------------------------------------------------------

SALES_PRODUCT_BUTTONS: list[str] = [
    "View Specs",
    "Book a Demo",
    "Get a Quote",
]

SALES_DISCOVERY_BUTTONS: list[str] = [
    "Which Suits Me?",
    "View Specs",
    "Book a Demo",
]

SALES_COMPARE_BUTTONS: list[str] = [
    "Compare Models",
    "View Specs",
    "Get a Quote",
]

SALES_CONTACT_BUTTONS: list[str] = [
    "Get a Quote",
    "Book a Demo",
    "Talk to Expert",
]

POST_RECOMMENDATION_BUTTONS: list[str] = [
    "View Specs",
    "Compare Models",
    "Book a Demo",
    "Get a Quote",
]


# ---------------------------------------------------------------------------
# Default button sets used by rag_services.py get_fallback_buttons()
# ---------------------------------------------------------------------------

NEW_CUSTOMER_BUTTONS: list[str] = SALES_DISCOVERY_BUTTONS

EXISTING_CUSTOMER_BUTTONS: list[str] = [
    "Request Engineer",
    "Order Spare Parts",
    "Schedule Calibration",
    "Call Support",
]


# ---------------------------------------------------------------------------
# Shared workflow-router intent buttons
# Entries common to both NEW and EXISTING customer intent dicts.
# Reference this dict via **_SHARED_WORKFLOW_BUTTONS to avoid duplication.
# ---------------------------------------------------------------------------

_SHARED_WORKFLOW_BUTTONS: dict[str, list[str]] = {
    # Catalogue aliases
    "product_catalog":              ["Which Suits Me?", "View Specs", "Get a Quote"],
    "sales_catalog":                ["Which Suits Me?", "View Specs", "Get a Quote"],
    # Common sales intents
    "product_information":          SALES_PRODUCT_BUTTONS,
    "model_comparison":             SALES_COMPARE_BUTTONS,
    "pricing_quote":                ["Get a Quote", "Request Quotation", "Talk to Expert"],
    "demo_request":                 ["Book a Demo", "Confirm Demo", "Talk to Expert"],
    "recommendation":               POST_RECOMMENDATION_BUTTONS,
    # Workflow-router stage aliases
    "guided_category":              SALES_DISCOVERY_BUTTONS,
    "guided_detail":                SALES_DISCOVERY_BUTTONS,
    "guided_frequency":             SALES_DISCOVERY_BUTTONS,
    "guided_recommendation":        POST_RECOMMENDATION_BUTTONS,
    "guided_recommendation_updated": POST_RECOMMENDATION_BUTTONS,
    "post_recommendation_locked":   POST_RECOMMENDATION_BUTTONS,
    "specs_choose_product":         SALES_PRODUCT_BUTTONS,
    "quote_choose_product":         SALES_CONTACT_BUTTONS,
    "demo_choose_product":          SALES_CONTACT_BUTTONS,
    "compare_recommended":          SALES_COMPARE_BUTTONS,
}


# ---------------------------------------------------------------------------
# Intent-specific button sets
# ---------------------------------------------------------------------------

NEW_CUSTOMER_INTENT_BUTTONS: dict[str, list[str]] = {
    "general_support":              SALES_DISCOVERY_BUTTONS,
    "machine_selection":            SALES_DISCOVERY_BUTTONS,
    "use_cases":                    ["See Use Cases", "Which Suits Me?", "Book a Demo"],
    **_SHARED_WORKFLOW_BUTTONS,
}

EXISTING_CUSTOMER_INTENT_BUTTONS: dict[str, list[str]] = {
    # Support intents
    "general_support":              ["Request Engineer", "Call Support", "Report Issue"],
    "service_issue":                ["Request Engineer", "Call Support", "Report Issue"],
    "software_accessories":         ["Software Help", "Request Engineer", "Call Support"],
    "spare_parts":                  ["Order Spare Parts", "Request Engineer", "Call Support"],
    "calibration_service":          ["Schedule Calibration", "Get Certificate", "Request Engineer"],
    "calibration":                  ["Schedule Calibration", "Get Certificate", "Request Engineer"],
    "amc_warranty":                 ["AMC Renewal", "Call Support", "Request Engineer"],
    "warranty_support":             ["AMC Renewal", "Call Support", "Request Engineer"],
    "complaint":                    ["Report Issue", "Request Engineer", "Call Support"],
    "contact_support":              ["Call Support", "Request Engineer", "Report Issue"],
    # Sales intents (existing customer asking for new machine/upgrade)
    "machine_selection":            SALES_DISCOVERY_BUTTONS,
    "upgrade_replacement":          SALES_CONTACT_BUTTONS,
    **_SHARED_WORKFLOW_BUTTONS,
}


__all__ = [
    "MAIN_PROMPT",
    "EXISTING_CUSTOMER_PROMPT",
    "NEW_CUSTOMER_PROMPT",
    "NEW_CUSTOMER_BUTTONS",
    "EXISTING_CUSTOMER_BUTTONS",
    "NEW_CUSTOMER_INTENT_BUTTONS",
    "EXISTING_CUSTOMER_INTENT_BUTTONS",
    "SALES_PRODUCT_BUTTONS",
    "SALES_DISCOVERY_BUTTONS",
    "SALES_COMPARE_BUTTONS",
    "SALES_CONTACT_BUTTONS",
    "POST_RECOMMENDATION_BUTTONS",
]