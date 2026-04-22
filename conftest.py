"""
conftest.py — pytest configuration
Adds the project root to sys.path so tests can import app.py directly.
"""
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(__file__))
