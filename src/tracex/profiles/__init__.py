"""Per-source message protocols and concrete case-reading evidence.

Filenames retain registered source IDs, including hyphens; use load_profile.
"""

import importlib.util
from pathlib import Path


def source_ids():
    return sorted(path.stem for path in Path(__file__).parent.glob('*.py')
                  if not path.name.startswith('_'))


def load_profile(source):
    path = Path(__file__).parent / (source + '.py')
    spec = importlib.util.spec_from_file_location('tracex.profiles.' + source, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROFILE
