from app.services.llm_service import chat_completion
class HallucinationGuardrail:
    @staticmethod
    def check(response: str, context: str) -> bool:
        prompt = f"""Analyze the response against the provided context.
        Does the response contain any factual claims NOT present in the context?
        Context: {context}
        Response: {response}

        Respond ONLY with 'GROUNDED' or 'HALLUCINATION'."""

        check_res = chat_completion([{"role": "user", "content": prompt}])
        # Catches both "HALLUCINATION" and misspelled "HALUCINATION"
        return "HALLUCIN" not in check_res.upper()

class RelevanceJudge:
    @staticmethod
    def is_relevant(user_input: str, response: str) -> bool:
        prompt = f"""Does this response accurately and relevantly answer the user's question?
        User Input: {user_input}
        Response: {response}

        Respond ONLY with 'RELEVANT' or 'IRRELEVANT'."""

        check_res = chat_completion([{"role": "user", "content": prompt}])
        return "IRRELEVANT" not in check_res.upper()