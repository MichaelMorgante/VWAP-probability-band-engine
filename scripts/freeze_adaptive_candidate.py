from pathlib import Path
from src.adaptive_prospective import freeze

if __name__=="__main__":
    m=freeze(Path(__file__).resolve().parents[1])
    print("FROZEN, NOT ACTIVATED:",m["candidate_id"])
    print("Original profile source dates:",m["source_sessions"])