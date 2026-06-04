"""EveryTongue — Low-Resource Machine Translation toolkit.

Train a neural translator for any language from a spreadsheet of sentence pairs.
"""

__version__ = "0.1.0"

import os

# EveryTongue is pure PyTorch. Telling transformers to skip its TensorFlow/Flax
# integrations avoids hard crashes on machines where an incompatible
# TF/Keras 3 install is lying around.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from everytongue.translate import Translator

__all__ = ["Translator", "__version__"]
