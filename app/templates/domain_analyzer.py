"""
Domain Analyzer for API Context

Analyzes OpenAPI specifications to determine the API domain/type
and provides context-specific hints for better LLM value generation.

This replaces hardcoded value pools with intelligent, context-aware suggestions.
"""

from typing import Dict, List
from loguru import logger


class APIDomainAnalyzer:
    """
    Analyzes API specifications to determine domain and provide context.

    Replaces hardcoded VALUE_POOLS with intelligent domain detection.
    """

    # Domain keywords for detection
    DOMAIN_KEYWORDS = {
        "weather": ["weather", "meteo", "forecast", "temperature", "climate", "precipitation"],
        "ecommerce": ["shop", "product", "order", "cart", "store", "commerce", "inventory", "purchase", "payment"],
        "social": ["post", "tweet", "comment", "like", "follow", "friend", "message", "profile", "feed"],
        "user_management": ["user", "account", "profile", "auth", "login", "register", "permission", "role"],
        "finance": ["transaction", "payment", "invoice", "billing", "account", "balance", "transfer"],
        "booking": ["reservation", "booking", "appointment", "schedule", "availability", "calendar"],
        "content": ["article", "blog", "content", "page", "document", "media", "file"],
        "analytics": ["metric", "analytics", "statistic", "report", "dashboard", "insight"],
        "notification": ["notification", "alert", "message", "email", "sms", "push"],
        "location": ["location", "address", "map", "coordinates", "place", "venue", "gps"],
    }

    # Context-specific value generation hints per domain
    DOMAIN_CONTEXTS = {
        "weather": {
            "description": "Weather and meteorological data API",
            "parameter_hints": {
                "city": "Use real city names from different continents (e.g., Tokyo, Paris, New York, Sydney)",
                "country": "Use real country names matching the cities",
                "units": "Use standard meteorological units: celsius, fahrenheit, kelvin",
                "lat": "Use realistic latitude values (-90 to 90)",
                "lon": "Use realistic longitude values (-180 to 180)",
            },
            "examples": """
Examples for weather API:
- city: ["Tokyo", "Paris", "New York", "Sydney", "Berlin"]
- country: ["Japan", "France", "USA", "Australia", "Germany"]
- units: ["celsius", "fahrenheit", "kelvin"]
- forecast_days: [1, 3, 5, 7, 10]
""",
            "generation_rules": """
Rules for weather API:
- Use REAL geographic locations (no fictional cities)
- Temperature units must be scientifically accurate
- Coordinates must be valid lat/lon ranges
- Forecast periods should be realistic (1-14 days)
"""
        },

        "ecommerce": {
            "description": "E-commerce and online shopping API",
            "parameter_hints": {
                "product_name": "Use realistic product names for common categories",
                "category": "Use standard retail categories: electronics, clothing, books, home, sports",
                "price": "Use realistic price ranges appropriate for the category",
                "status": "Use: pending, processing, shipped, delivered, cancelled, returned",
                "quantity": "Use realistic quantities (1-100 for retail, higher for wholesale)",
            },
            "examples": """
Examples for e-commerce API:
- product_name: ["Wireless Headphones", "Cotton T-Shirt", "Science Fiction Book", "Coffee Maker"]
- category: ["electronics", "clothing", "books", "home", "sports"]
- status: ["pending", "processing", "shipped", "delivered", "cancelled"]
- price: [19.99, 49.99, 99.99, 299.99]
""",
            "generation_rules": """
Rules for e-commerce:
- Product names should sound like real retail items
- Categories should be common retail categories
- Prices should be realistic for the category (no $999999)
- Order statuses should follow typical e-commerce workflow
"""
        },

        "social": {
            "description": "Social media and networking API",
            "parameter_hints": {
                "username": "Use realistic usernames (alphanumeric, underscores, 3-20 chars)",
                "content": "Use realistic post/comment text",
                "hashtag": "Use popular topic hashtags without the # symbol",
                "status": "Use: draft, published, archived, deleted",
            },
            "examples": """
Examples for social media API:
- username: ["alex_smith", "travel_enthusiast", "tech_guru", "foodie_jane"]
- post_type: ["text", "image", "video", "link"]
- visibility: ["public", "private", "friends", "followers"]
- reaction: ["like", "love", "laugh", "wow", "sad", "angry"]
""",
            "generation_rules": """
Rules for social media:
- Usernames should follow platform conventions
- Content should be appropriate and realistic
- Privacy settings should reflect common options
- Reactions/interactions should match platform features
"""
        },

        "user_management": {
            "description": "User and account management API",
            "parameter_hints": {
                "email": "Use realistic email addresses with various domains",
                "username": "Use alphanumeric usernames, 3-20 characters",
                "role": "Use: admin, moderator, user, guest",
                "status": "Use: active, inactive, suspended, pending",
            },
            "examples": """
Examples for user management API:
- email: ["john.doe@company.com", "sarah.smith@email.com", "alex.jones@example.org"]
- username: ["john_doe", "sarah_s", "alex_jones_123"]
- role: ["admin", "moderator", "user", "guest"]
- status: ["active", "inactive", "suspended", "pending_verification"]
""",
            "generation_rules": """
Rules for user management:
- Email addresses must follow valid email format
- Usernames should be realistic (avoid test1, user1)
- Roles should follow common RBAC patterns
- Account statuses should reflect typical user lifecycle
"""
        },

        "finance": {
            "description": "Financial services and transactions API",
            "parameter_hints": {
                "amount": "Use realistic transaction amounts with 2 decimal places",
                "currency": "Use ISO 4217 currency codes: USD, EUR, GBP, JPY, etc.",
                "status": "Use: pending, completed, failed, refunded, cancelled",
                "account_id": "Use realistic account ID formats (e.g., ACC123456789)",
            },
            "examples": """
Examples for finance API:
- amount: [50.00, 125.50, 1000.00, 5000.99]
- currency: ["USD", "EUR", "GBP", "JPY", "AUD"]
- status: ["pending", "completed", "failed", "refunded"]
- transaction_type: ["debit", "credit", "transfer", "payment"]
""",
            "generation_rules": """
Rules for finance API:
- Amounts must have exactly 2 decimal places
- Currency codes must be valid ISO 4217 codes
- Transaction IDs should follow realistic formats
- Amounts should be positive for most transaction types
"""
        },

        "generic": {
            "description": "General purpose API",
            "parameter_hints": {},
            "examples": """
Examples for generic API:
- id: ["abc123", "def456", "ghi789"]
- status: ["active", "inactive", "pending"]
- name: ["Alpha", "Beta", "Gamma"]
""",
            "generation_rules": """
Rules for generic API:
- Generate realistic, production-ready values
- Avoid placeholder values like 'foo', 'bar', 'test'
- Use appropriate data types
"""
        },
    }

    @classmethod
    def analyze(cls, api_title: str, api_description: str = "", paths: dict = None) -> Dict[str, str]:
        """
        Analyze API specification to determine domain and get context.

        Args:
            api_title: API title from OpenAPI spec
            api_description: API description from OpenAPI spec
            paths: Optional paths dictionary for endpoint analysis

        Returns:
            Dictionary with domain, description, examples, and generation rules
        """
        # Combine text for analysis
        analysis_text = f"{api_title} {api_description}".lower()

        # Add endpoint paths to analysis if available
        if paths:
            endpoint_text = " ".join(paths.keys()).lower()
            analysis_text += " " + endpoint_text

        # Score each domain based on keyword matches
        domain_scores = {}
        for domain, keywords in cls.DOMAIN_KEYWORDS.items():
            score = sum(1 for keyword in keywords if keyword in analysis_text)
            if score > 0:
                domain_scores[domain] = score

        # Select domain with highest score
        if domain_scores:
            detected_domain = max(domain_scores, key=domain_scores.get)
            confidence = domain_scores[detected_domain]
            logger.info(f"Detected API domain: {detected_domain} (confidence: {confidence} keyword matches)")
        else:
            detected_domain = "generic"
            logger.info("No specific domain detected, using generic context")

        # Get context for detected domain
        context = cls.DOMAIN_CONTEXTS.get(detected_domain, cls.DOMAIN_CONTEXTS["generic"])

        return {
            "domain": detected_domain,
            "description": context["description"],
            "parameter_hints": context.get("parameter_hints", {}),
            "examples": context["examples"],
            "generation_rules": context["generation_rules"],
        }

    @classmethod
    def get_parameter_hint(cls, domain: str, param_name: str) -> str:
        """
        Get specific hint for a parameter based on domain.

        Args:
            domain: Detected API domain
            param_name: Parameter name to get hint for

        Returns:
            Hint string or empty string if no specific hint
        """
        context = cls.DOMAIN_CONTEXTS.get(domain, cls.DOMAIN_CONTEXTS["generic"])
        hints = context.get("parameter_hints", {})

        # Check for exact match
        if param_name in hints:
            return hints[param_name]

        # Check for partial match (e.g., "user_email" matches "email")
        param_lower = param_name.lower()
        for hint_key, hint_value in hints.items():
            if hint_key in param_lower or param_lower in hint_key:
                return hint_value

        return ""
