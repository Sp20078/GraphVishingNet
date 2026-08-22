"""Entry point for: python -m src.graphvishingnet.model.*

Examples:
    python -m src.graphvishingnet.model.features
    python -m src.graphvishingnet.model.train --model rgcn
    python -m src.graphvishingnet.model.train --model graphsage
"""
import sys

if "train" in sys.modules or "train" in __name__:
    from .train import main
elif "features" in __name__:
    from .features import main
else:
    from .train import main

if __name__ == "__main__":
    main()
