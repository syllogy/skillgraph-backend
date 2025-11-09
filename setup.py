"""
skillgraph Base - Production-ready agent framework with skills-based architecture.

Copyright 2025 Tejas Parthasarathi Sudarshan
Licensed under the Apache License, Version 2.0
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

_ = setup(
    name="skillgraph",
    version="1.0.0",
    author="Tejas Parthasarathi Sudarshan",
    author_email="t@fanpit.live",
    description="Agent framework with skills-based architecture, learning, and reflexion",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/tejassudsfp/skillgraph",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "docs"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.12",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.4",
            "pytest-asyncio>=0.23.3",
            "pytest-cov>=4.1.0",
            "mypy>=1.8.0",
        ],
        "gpu": [
            "torch>=2.1.0",
            "transformers>=4.36.0",
        ],
        "aws": [
            "boto3>=1.34.0",
        ],
        "azure": [
            "azure-identity>=1.15.0",
            "azure-openai>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "skillgraph=skillgraph.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "skillgraph": ["py.typed"],
    },
)
