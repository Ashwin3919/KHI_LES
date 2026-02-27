"""Root conftest.py — ensures project root is importable from tests."""
import sys
import os

# Add project root to sys.path so 'src', 'sim_io', 'postprocess' etc. are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
