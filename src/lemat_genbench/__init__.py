"""LeMat-GenBench: Benchmark suite for generative models for materials.

This package provides a comprehensive benchmarking framework for evaluating 
material generation models across multiple metrics including validity, 
distribution, diversity, novelty, uniqueness, and stability.
"""

from .cli import main

__version__ = "0.2.0"

__all__ = ["main"]
