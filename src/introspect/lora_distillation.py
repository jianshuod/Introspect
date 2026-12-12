"""Entry point for existing selective LoRA commands."""
import sys

from src.train import frozen_prefix

if __name__ == '__main__':
    frozen_prefix.main()
else:
    sys.modules[__name__] = frozen_prefix
