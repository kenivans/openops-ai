from dataclasses import dataclass


@dataclass
class Route:
    task_type: str
    complexity: str
    providers: list[str]


def classify_task(prompt: str) -> Route:
    text = prompt.lower()

    complex_terms = (
        "compare", "analyze", "research", "architecture",
        "evaluate", "debug", "design", "multiple steps"
    )

    complex_task = (
        len(prompt.split()) > 80
        or any(term in text for term in complex_terms)
    )

    task_type = "code" if any(
        term in text for term in ("python", "code", "program", "debug")
    ) else "general"

    return Route(
        task_type=task_type,
        complexity="complex" if complex_task else "simple",
        providers=["openai", "anthropic"] if complex_task else ["openai"]
    )


def evaluate_responses(responses: list[str]) -> dict:
    """Select the first successful response without claiming quality verification."""
    valid_indices = [
        index for index, response in enumerate(responses)
        if isinstance(response, str) and response.strip()
    ]

    if not valid_indices:
        return {
            "status": "failed",
            "reason": "No usable provider responses",
            "selected_index": None,
            "selection_method": "none"
        }

    return {
        "status": "completed",
        "selected_index": valid_indices[0],
        "selection_method": "first_successful_response",
        "candidates": len(valid_indices),
        "warning": (
            "Responses have not undergone semantic quality assessment "
            "or factual verification."
        )
    }
