"""
conftest.py
-----------
Shared pytest fixtures and path configuration for all test modules.
"""

import sys
from pathlib import Path

# Ensure both the project root and the ingestion package are on sys.path
# so imports in test files work regardless of where pytest is invoked from.
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ingestion"))
