import sys
from pathlib import Path

# permet `pytest` depuis la racine du dépôt (import de src.*)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
