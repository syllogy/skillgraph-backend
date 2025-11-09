"""
Skill Registry - Central registry for all skills

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from typing import Any, Optional

from .base import BaseSkill


class SkillRegistry:
    """
    Central registry for all skills.

    Manages skill lifecycle:
    - Registration
    - Retrieval
    - Listing

    Loads skills from:
    - Built-in (shipped with skillgraph)
    - Custom (user-defined in their codebase)
    """

    def __init__(self):
        """Initialize skill registry."""
        self._skills: dict[str, BaseSkill] = {}

    def register(self, skill: BaseSkill) -> None:
        """
        Register a skill.

        Args:
            skill: Skill instance to register
        """
        if skill.name in self._skills:
            print(f"[SkillRegistry] Warning: Overwriting existing skill: {skill.name}")

        self._skills[skill.name] = skill
        print(f"[SkillRegistry] Registered skill: {skill.name}")

    def get(self, name: str) -> Optional[BaseSkill]:
        """
        Get skill by name.

        Args:
            name: Skill name

        Returns:
            Skill instance if found, None otherwise
        """
        return self._skills.get(name)

    def get_all(self) -> list[BaseSkill]:
        """
        Get all registered skills.

        Returns:
            List of all skill instances
        """
        return list(self._skills.values())

    def list_skills(self) -> list[dict[str, Any]]:
        """
        List all skills with metadata.

        Returns:
            List of skill metadata dicts
        """
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "use_cases": skill.use_cases,
                "example_queries": skill.example_queries,
                "keywords": skill.keywords,
                "guardrails": [g.name for g in skill.guardrails]
            }
            for skill in self._skills.values()
        ]

    def get_function_schemas(self) -> list[dict[str, Any]]:
        """
        Get OpenAI-compatible function/tool schemas for all skills.

        Returns function definitions that LLMs can use for function calling.

        Returns:
            List of function schema dicts in OpenAI format
        """
        schemas = []
        for skill in self._skills.values():
            # Build parameter schema
            parameters = {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": f"The user's query that requires {skill.name}"
                    }
                },
                "required": ["query"]
            }

            # Build function schema
            schema = {
                "type": "function",
                "function": {
                    "name": skill.name,
                    "description": skill.description,
                    "parameters": parameters
                }
            }

            schemas.append(schema)

        return schemas

    def remove(self, name: str) -> bool:
        """
        Remove a skill from registry.

        Args:
            name: Skill name

        Returns:
            True if skill was removed, False if not found
        """
        if name in self._skills:
            del self._skills[name]
            print(f"[SkillRegistry] Removed skill: {name}")
            return True
        return False

    async def load_builtin_skills(self) -> None:
        """Load built-in skills shipped with skillgraph."""
        from .builtin.calculator_skill import CalculatorSkill
        from .builtin.web_search_skill import WebSearchSkill
        from .builtin.ticket_booking_skill import TicketBookingSkill
        from .builtin.skillgraph_docs_skill import SkillgraphDocsSkill

        builtin_skills = [
            WebSearchSkill(),
            CalculatorSkill(),
            TicketBookingSkill(),  # Example interactive skill
            SkillgraphDocsSkill(),  # Documentation RAG skill
        ]

        for skill in builtin_skills:
            self.register(skill)

        print(f"[SkillRegistry] Loaded {len(builtin_skills)} built-in skills")

    async def load_custom_skills(self) -> None:
        """
        Load custom skills from skills/custom/ directory.

        This auto-discovers Python files in the custom directory
        and loads skill classes.
        """
        try:
            import importlib
            from pathlib import Path

            # Get custom skills directory
            custom_dir = Path(__file__).parent / "custom"

            if not custom_dir.exists():
                print("[SkillRegistry] No custom skills directory found")
                return

            # Find all Python files
            skill_files = list(custom_dir.glob("*_skill.py"))

            loaded_count = 0
            for skill_file in skill_files:
                try:
                    # Import module
                    module_name = f"skillgraph.skills.custom.{skill_file.stem}"
                    module = importlib.import_module(module_name)

                    # Find skill classes (classes ending with "Skill")
                    for attr_name in dir(module):
                        if attr_name.endswith("Skill") and attr_name != "BaseSkill":
                            skill_class = getattr(module, attr_name)

                            # Instantiate and register
                            try:
                                skill = skill_class()
                                self.register(skill)
                                loaded_count += 1
                            except Exception as e:
                                print(f"[SkillRegistry] Failed to instantiate {attr_name}: {e}")

                except Exception as e:
                    print(f"[SkillRegistry] Failed to load {skill_file.name}: {e}")

            if loaded_count > 0:
                print(f"[SkillRegistry] Loaded {loaded_count} custom skills")

        except Exception as e:
            print(f"[SkillRegistry] Error loading custom skills: {e}")

    def __len__(self) -> int:
        """Get number of registered skills."""
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        """Check if skill is registered."""
        return name in self._skills

    def __repr__(self) -> str:
        """String representation of registry."""
        return f"<SkillRegistry: {len(self._skills)} skills registered>"
