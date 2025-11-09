"""
Skills - Self-contained capabilities that understand and execute tasks

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from .base import BaseSkill
from .builtin import CalculatorSkill, WebSearchSkill
from .composite import CompositeSkill, DynamicCompositeSkill, Phase
from .registry import SkillRegistry
from .router import HybridSkillRouter

__all__ = [
    # Base classes
    "BaseSkill",
    "CompositeSkill",
    "Phase",
    "DynamicCompositeSkill",
    # Infrastructure
    "SkillRegistry",
    "HybridSkillRouter",
    # Built-in skills
    "WebSearchSkill",
    "CalculatorSkill",
]
