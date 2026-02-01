"""
Tests for Quality Module (Generator-Critic)
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.quality import GeneratorCritic, CriticFeedback


class TestCriticFeedback:
    """Tests for CriticFeedback model."""

    def test_critic_feedback_validation(self):
        """Test CriticFeedback validation."""
        feedback = CriticFeedback(
            quality_score=0.85,
            issues=["Minor formatting issue"],
            approved=True,
            suggestions=["Consider adding description"]
        )

        assert feedback.quality_score == 0.85
        assert feedback.approved is True
        assert len(feedback.issues) == 1

    @pytest.mark.parametrize("score,should_raise", [
        (0.0, False),  # Valid minimum
        (1.0, False),  # Valid maximum
        (0.5, False),  # Valid middle
        (1.5, True),   # Invalid (too high)
        (-0.1, True),  # Invalid (negative)
    ])
    def test_quality_score_bounds(self, score, should_raise):
        """Test quality score must be between 0 and 1."""
        if should_raise:
            with pytest.raises(Exception):  # Pydantic validation error
                CriticFeedback(quality_score=score, issues=[], approved=True)
        else:
            # Valid scores should not raise
            CriticFeedback(quality_score=score, issues=[], approved=(score >= 0.5))


@pytest.mark.asyncio
class TestGeneratorCritic:
    """Tests for GeneratorCritic."""

    @pytest.fixture
    def mock_agent_result(self):
        """Create a mock agent result."""
        result = MagicMock()
        result.data = CriticFeedback(
            quality_score=0.9,
            issues=[],
            approved=True,
            suggestions=[]
        )
        return result

    @pytest.fixture
    def critic(self):
        """Create a GeneratorCritic instance with mocked agent."""
        with patch('app.core.quality.Agent') as mock_agent:
            return GeneratorCritic(model="test-model")

    async def test_critique_success(self, critic, mock_agent_result):
        """Test successful critique."""
        critic.critic_agent.run = AsyncMock(return_value=mock_agent_result)

        feedback = await critic.critique(
            query="Get weather in Rome",
            generated={"operation_id": "get_weather", "parameters": {"city": "Rome"}}
        )

        assert isinstance(feedback, CriticFeedback)
        assert feedback.approved is True
        assert feedback.quality_score == 0.9

    async def test_critique_with_expected_schema(self, critic, mock_agent_result):
        """Test critique with expected schema."""
        critic.critic_agent.run = AsyncMock(return_value=mock_agent_result)

        expected_schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"}
            }
        }

        feedback = await critic.critique(
            query="Get weather",
            generated={"city": "Rome"},
            expected_schema=expected_schema
        )

        assert isinstance(feedback, CriticFeedback)

    async def test_critique_failure_handling(self, critic):
        """Test handling of critique failure."""
        critic.critic_agent.run = AsyncMock(side_effect=Exception("Critique failed"))

        feedback = await critic.critique(
            query="Test query",
            generated={"test": "data"}
        )

        # Should return failed feedback instead of raising
        assert feedback.quality_score == 0.0
        assert feedback.approved is False
        assert len(feedback.issues) > 0
        assert "Critique failed" in feedback.issues[0]

    async def test_critique_batch(self, critic, mock_agent_result):
        """Test batch critique."""
        critic.critic_agent.run = AsyncMock(return_value=mock_agent_result)

        queries = ["Query 1", "Query 2"]
        generated_calls = [{"op": "op1"}, {"op": "op2"}]

        feedbacks = await critic.critique_batch(queries, generated_calls)

        assert len(feedbacks) == 2
        assert all(isinstance(f, CriticFeedback) for f in feedbacks)

    async def test_critique_batch_mismatched_length(self, critic):
        """Test batch critique with mismatched lengths."""
        queries = ["Query 1"]
        generated_calls = [{"op": "op1"}, {"op": "op2"}]

        with pytest.raises(ValueError):
            await critic.critique_batch(queries, generated_calls)

    def test_get_stats(self, critic):
        """Test statistics calculation."""
        feedbacks = [
            CriticFeedback(quality_score=0.9, issues=[], approved=True, suggestions=[]),
            CriticFeedback(quality_score=0.7, issues=["Issue 1"], approved=True, suggestions=[]),
            CriticFeedback(quality_score=0.5, issues=["Issue 2"], approved=False, suggestions=[]),
        ]

        stats = critic.get_stats(feedbacks)

        assert stats["total"] == 3
        assert stats["approved"] == 2
        assert stats["rejected"] == 1
        assert stats["approval_rate"] == pytest.approx(2/3, abs=0.01)
        assert stats["average_score"] == pytest.approx(0.7, abs=0.01)
        assert stats["total_issues"] == 2

    def test_get_stats_empty(self, critic):
        """Test statistics with empty feedback list."""
        stats = critic.get_stats([])

        assert stats == {}
