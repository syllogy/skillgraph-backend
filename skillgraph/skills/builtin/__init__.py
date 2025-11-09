"""
Built-in Skills - Core skills shipped with skillgraph

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from .calculator_skill import CalculatorSkill
from .web_search_skill import WebSearchSkill
from .skillgraph_docs_skill import SkillgraphDocsSkill

__all__ = [
    "WebSearchSkill",
    "CalculatorSkill",
    "SkillgraphDocsSkill",
]
