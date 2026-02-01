"""
Quality Assurance Module

Implements Generator-Critic pattern for quality control.
"""

from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from app.config import settings


class CriticFeedback(BaseModel):
    """Feedback from the critic agent."""

    quality_score: float = Field(ge=0, le=1, description="Overall quality score")
    issues: list[str] = Field(default_factory=list, description="List of issues found")
    approved: bool = Field(description="Whether the generation is approved")
    suggestions: list[str] = Field(default_factory=list, description="Improvement suggestions")


class GeneratorCritic:
    """
    Generator-Critic pattern for quality assurance.

    The critic agent evaluates generated function calls for:
    1. Syntactic correctness
    2. Semantic relevance to the query
    3. Parameter type correctness
    4. Overall quality

    Usage:
        critic = GeneratorCritic()
        feedback = await critic.critique(query, generated_call)
        if feedback.approved:
            # Use the generated call
            pass
        else:
            # Regenerate or log issues
            logger.warning(f"Issues: {feedback.issues}")
    """

    def __init__(self, model: Optional[str] = None):
        """
        Initialize the critic.

        Args:
            model: Model to use for critique (defaults to GENERATOR_MODEL)
        """
        self.model = model or settings.GENERATOR_MODEL

        # Create critic agent
        self.critic_agent = Agent(
            self.model,
            result_type=CriticFeedback,
            system_prompt=(
                "You are a quality critic for API function call generation.\n"
                "Evaluate generated function calls using these criteria:\n\n"
                "1. SYNTACTIC CORRECTNESS (0-0.25):\n"
                "   - Valid JSON/Python syntax: +0.25\n"
                "   - Invalid syntax: 0.0 (automatic rejection)\n\n"
                "2. SEMANTIC RELEVANCE (0-0.25):\n"
                "   - Function perfectly matches query intent: +0.25\n"
                "   - Function somewhat relevant: +0.15\n"
                "   - Function unrelated to query: 0.0\n\n"
                "3. PARAMETER CORRECTNESS (0-0.25):\n"
                "   - All parameters have correct types and realistic values: +0.25\n"
                "   - Minor type mismatches: +0.15\n"
                "   - Wrong types or unrealistic values: 0.0\n\n"
                "4. COMPLETENESS (0-0.25):\n"
                "   - All required parameters present: +0.25\n"
                "   - Missing optional parameters only: +0.20\n"
                "   - Missing required parameters: 0.0\n\n"
                "Scoring:\n"
                "- 0.9-1.0: Excellent (approve)\n"
                "- 0.8-0.89: Good (approve)\n"
                "- 0.6-0.79: Needs improvement (reject with feedback)\n"
                "- Below 0.6: Poor (reject)\n\n"
                "Provide: score (sum of criteria), list of specific issues, approval decision."
            ),
            retries=1,
        )

        logger.debug(f"Initialized GeneratorCritic with model: {self.model}")

    async def critique(
        self,
        query: str,
        generated: dict | str,
        expected_schema: Optional[dict] = None,
    ) -> CriticFeedback:
        """
        Evaluate a generated function call.

        Args:
            query: Original user query
            generated: Generated function call (dict or JSON string)
            expected_schema: Optional expected schema for validation

        Returns:
            CriticFeedback with evaluation results
        """
        # Format the prompt
        prompt_parts = [
            f"**Query:** {query}",
            f"\n**Generated Function Call:**",
            f"```json\n{generated}\n```",
        ]

        if expected_schema:
            prompt_parts.append(f"\n**Expected Schema:**\n{expected_schema}")

        prompt_parts.append(
            "\n**Task:** Evaluate the function call quality and provide feedback."
        )

        prompt = "\n".join(prompt_parts)

        try:
            result = await self.critic_agent.run(prompt)
            feedback = result.data

            logger.debug(
                f"Critique result: score={feedback.quality_score:.2f}, "
                f"approved={feedback.approved}, issues={len(feedback.issues)}"
            )

            return feedback

        except Exception as e:
            logger.error(f"Critique failed: {e}")
            # Return a default "failed" feedback
            return CriticFeedback(
                quality_score=0.0,
                issues=[f"Critique failed: {str(e)}"],
                approved=False,
                suggestions=["Manual review required"],
            )

    async def critique_batch(
        self,
        queries: list[str],
        generated_calls: list[dict],
    ) -> list[CriticFeedback]:
        """
        Evaluate a batch of generated function calls.

        Args:
            queries: List of queries
            generated_calls: List of generated function calls

        Returns:
            List of CriticFeedback for each call
        """
        if len(queries) != len(generated_calls):
            raise ValueError("Number of queries and generated calls must match")

        feedbacks = []
        for query, generated in zip(queries, generated_calls):
            feedback = await self.critique(query, generated)
            feedbacks.append(feedback)

        return feedbacks

    def get_stats(self, feedbacks: list[CriticFeedback]) -> dict:
        """
        Get statistics from a batch of feedbacks.

        Args:
            feedbacks: List of CriticFeedback

        Returns:
            Dictionary with statistics
        """
        if not feedbacks:
            return {}

        approved_count = sum(1 for f in feedbacks if f.approved)
        avg_score = sum(f.quality_score for f in feedbacks) / len(feedbacks)

        # Collect all issues
        all_issues = []
        for f in feedbacks:
            all_issues.extend(f.issues)

        # Count issue types
        issue_counts = {}
        for issue in all_issues:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1

        return {
            "total": len(feedbacks),
            "approved": approved_count,
            "rejected": len(feedbacks) - approved_count,
            "approval_rate": approved_count / len(feedbacks),
            "average_score": avg_score,
            "total_issues": len(all_issues),
            "common_issues": sorted(
                issue_counts.items(), key=lambda x: x[1], reverse=True
            )[:5],
        }
