"""LLM-driven orchestration engine for chatbot routing.

This module implements the new LLM-orchestration approach where:
- Intent classification is delegated to LLM (not regex rules)
- Tool calling is explicit (search_kb, create_quote, etc.)
- Reduces rule-based logic from 70% to 10%
- Increases LLM generation from 10% to 70%
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass

from app.services.llm_service import chat_completion

logger = logging.getLogger(__name__)

# Intent Types
INTENT_PRODUCT_QUESTION = "product_question"
INTENT_COMPARISON = "product_comparison"
INTENT_QUOTE = "quote_request"
INTENT_DEMO = "demo_request"
INTENT_SERVICE = "service_request"
INTENT_CALIBRATION = "calibration_request"
INTENT_SPARE_PARTS = "spare_parts_request"
INTENT_AMC_RENEWAL = "amc_renewal"
INTENT_SMALLTALK = "smalltalk"
INTENT_GUIDED_SELECTION = "guided_selection"
INTENT_UNCLEAR = "unclear"

VALID_INTENTS = {
    INTENT_PRODUCT_QUESTION,
    INTENT_COMPARISON,
    INTENT_QUOTE,
    INTENT_DEMO,
    INTENT_SERVICE,
    INTENT_CALIBRATION,
    INTENT_SPARE_PARTS,
    INTENT_AMC_RENEWAL,
    INTENT_SMALLTALK,
    INTENT_GUIDED_SELECTION,
    INTENT_UNCLEAR,
}

# Tool Types
TOOL_SEARCH_KB = "search_kb"
TOOL_CREATE_QUOTE = "create_quote"
TOOL_CREATE_DEMO = "create_demo"
TOOL_CREATE_ENGINEER = "create_engineer"
TOOL_DIRECT_ANSWER = "direct_answer"
TOOL_GUIDED_FLOW = "guided_flow"

VALID_TOOLS = {
    TOOL_SEARCH_KB,
    TOOL_CREATE_QUOTE,
    TOOL_CREATE_DEMO,
    TOOL_CREATE_ENGINEER,
    TOOL_DIRECT_ANSWER,
    TOOL_GUIDED_FLOW,
}


@dataclass
class ClassificationResult:
    """Result of LLM intent classification."""
    intent: str
    confidence: float
    tool_to_call: str
    tool_parameters: Dict[str, Any]
    reasoning: str
    raw_response: str = ""


def _build_orchestrator_prompt(
    message: str,
    customer_type: str,
    machine_name: Optional[str] = None,
    conversation_history: Optional[list[str]] = None,
) -> str:
    """Build the orchestration prompt for LLM intent classification."""
    
    history_summary = ""
    if conversation_history and len(conversation_history) > 0:
        # Summarize last 3 messages
        history_summary = "\n".join(conversation_history[-3:])
        history_summary = f"\nRecent conversation:\n{history_summary}"
    
    machine_context = f"- Registered Machine: {machine_name}\n" if machine_name else ""
    
    prompt = f"""You are an intelligent orchestration AI for SIPCON precision measurement equipment support.

Your role: Analyze the customer's message and decide the best action to take.

Customer Context:
- Type: {customer_type} (new customer = product inquiry / existing customer = support)
{machine_context}{history_summary}

Available Tools:
1. search_kb - Search knowledge base for technical information, product specs, or comparison. Use this for specific product questions (e.g., "SVI-PQ-36 accuracy").
2. create_quote - Generate a quote or pricing request. Use when customer asks for price, cost, or quote.
3. create_demo - Schedule a product demonstration. Use when customer wants to see the machine or book a demo.
4. create_engineer - Request engineer support, service visit, calibration, or spare parts. Use for technical issues or service requests.
5. guided_flow - Help user choose a machine. Use for "which machine fits me", "help me choose", "suggest a machine for my industry" or when a user provides an industry/application like "I inspect cables".
6. direct_answer - Answer simple greetings, thanks, or general conversation.

Customer Message: "{message}"

Analyze the intent and respond ONLY with valid JSON (no markdown, no code blocks):

{{
    "intent": "product_question|product_comparison|quote_request|demo_request|service_request|calibration_request|spare_parts_request|amc_renewal|guided_selection|smalltalk|unclear",
    "confidence": <float 0-1>,
    "tool_to_call": "search_kb|create_quote|create_demo|create_engineer|guided_flow|direct_answer",
    "tool_parameters": {{
        "query": "the search query if using search_kb",
        "product": "machine name if known",
        "customer_type": "{customer_type}"
    }},
    "reasoning": "Brief explanation of choice"
}}

- If user message is a short answer (e.g. "VMM", "yes", "no", "it is stuck") to a previous question → direct_answer
- If user message is a simple greeting ("hi", "hello", "hey") or thanks → direct_answer
- If customer asks any technical question, specifications, machine features, or "how to" → search_kb
- If customer asks for comparison between machines → search_kb
- If customer mentions a machine model (e.g., "VMM", "SVI-PQ") as part of a conversation → search_kb (to provide details) or direct_answer (to acknowledge)
- If customer EXPLICITLY asks for a price, quote, or cost → create_quote
- If customer EXPLICITLY asks for a demo, trial, or to see the machine → create_demo
- If customer mentions "buying", "wants to see machines", "show me your range", or "choose a machine" → guided_flow
- If customer EXPLICITLY asks for an engineer visit, onsite support, or to book a service → create_engineer
- If the user is reporting a technical issue but hasn't asked for a visit yet, use search_kb first to try and provide a solution.
- If customer is unsure, needs guidance, or provides industry context → guided_flow
- Always include your reasoning
- Confidence should reflect how sure you are (0.5-1.0 range)

Respond with ONLY the JSON object, no other text."""
    
    return prompt


def classify_intent(
    message: str,
    customer_type: str = "new",
    machine_name: Optional[str] = None,
    conversation_history: Optional[list[str]] = None,
) -> ClassificationResult:
    """Classify user intent using LLM orchestration.
    
    Args:
        message: User's input message
        customer_type: "new" or "existing"
        machine_name: Customer's registered machine name (if applicable)
        conversation_history: Last few messages for context
    
    Returns:
        ClassificationResult with intent, tool choice, and parameters
    """
    
    try:
        prompt = _build_orchestrator_prompt(
            message,
            customer_type,
            machine_name,
            conversation_history,
        )
        
        # Call LLM for orchestration decision
        response = chat_completion(
            messages=[{"role": "user", "content": prompt}],
            customer_type=customer_type,
            system_prompt=None,
        )
        logger.info(f"Orchestrator raw response: {response}")
        
        # Parse JSON response
        response_text = response.strip()
        
        # Remove markdown code blocks if present
        if response_text.startswith("```"):
            if "json" in response_text[:20]:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            else:
                response_text = response_text.split("```")[1].strip()
        
        result_dict = json.loads(response_text)
        logger.info(f"Orchestrator parsed decision: {result_dict}")
        
        # Validate response structure
        intent = str(result_dict.get("intent", "")).lower().strip()
        confidence = float(result_dict.get("confidence", 0.5))
        tool_to_call = str(result_dict.get("tool_to_call", "")).lower().strip()
        tool_parameters = dict(result_dict.get("tool_parameters", {}))
        reasoning = str(result_dict.get("reasoning", ""))
        
        # Validate intent and tool
        if intent not in VALID_INTENTS:
            intent = INTENT_UNCLEAR
        if tool_to_call not in VALID_TOOLS:
            tool_to_call = TOOL_DIRECT_ANSWER
        
        # Ensure confidence in valid range
        confidence = max(0.0, min(1.0, confidence))
        
        return ClassificationResult(
            intent=intent,
            confidence=confidence,
            tool_to_call=tool_to_call,
            tool_parameters=tool_parameters,
            reasoning=reasoning,
            raw_response=response_text,
        )
    
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse orchestrator response: {e}")
        # Fallback to minimal classification
        return ClassificationResult(
            intent=INTENT_UNCLEAR,
            confidence=0.3,
            tool_to_call=TOOL_DIRECT_ANSWER,
            tool_parameters={"query": message},
            reasoning="Failed to parse orchestration response, using fallback",
            raw_response=str(e),
        )
    
    except Exception as e:
        logger.error(f"Orchestration error: {e}", exc_info=True)
        # Critical fallback
        return ClassificationResult(
            intent=INTENT_UNCLEAR,
            confidence=0.0,
            tool_to_call=TOOL_DIRECT_ANSWER,
            tool_parameters={"query": message},
            reasoning=f"Orchestration service error: {str(e)}",
        )


def extract_entities(
    message: str,
    classification: ClassificationResult,
) -> Dict[str, Any]:
    """Extract named entities from message for tool parameters.
    
    Uses LLM to extract: product, contact info, dates, issue details, etc.
    """
    
    extraction_prompt = f"""Extract key information from this message for SIPCON chatbot.

Message: "{message}"
Detected intent: {classification.intent}

Extract and return JSON with:
{{
    "product_names": ["list of mentioned products"],
    "company": "customer company if mentioned",
    "contact_name": "customer name if mentioned",
    "email": "email if mentioned",
    "phone": "phone number if mentioned",
    "issue_description": "problem description if applicable",
    "preferred_date": "date if mentioned",
    "budget": "budget if mentioned"
}}

Return ONLY valid JSON, no markdown."""
    
    try:
        response = chat_completion(
            messages=[{"role": "user", "content": extraction_prompt}],
            customer_type="new",
        )
        
        response_text = response.strip()
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            response_text = response_text.strip()
        
        entities = json.loads(response_text)
        return entities
    
    except Exception as e:
        logger.warning(f"Entity extraction failed: {e}")
        return {}


def get_orchestrator_decision(
    message: str,
    customer_type: str = "new",
    machine_name: Optional[str] = None,
    conversation_history: Optional[list[str]] = None,
) -> Tuple[ClassificationResult, Dict[str, Any]]:
    """Full orchestration: classify intent and extract entities.
    
    Returns:
        Tuple of (ClassificationResult, extracted_entities)
    """
    
    # Step 1: Classify intent
    classification = classify_intent(
        message,
        customer_type,
        machine_name,
        conversation_history,
    )
    
    # Step 2: Extract entities if needed for tools
    entities = {}
    if classification.tool_to_call != TOOL_DIRECT_ANSWER:
        entities = extract_entities(message, classification)
    
    return classification, entities
