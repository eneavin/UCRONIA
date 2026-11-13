"""Pluggable workloads.

The engine imports only ``sims.base``; concrete workloads are looked up by
name through ``sims.registry`` by the CLI, tests and experiments.
"""
