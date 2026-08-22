"""Entry point for: python -m src.graphvishingnet.neo4j"""
import sys

# Default to loader; use --queries flag to run queries
if "--queries" in sys.argv:
    from .queries import main
elif "--cypher" in sys.argv:
    from .queries import main
else:
    from .loader import main

if __name__ == "__main__":
    main()
