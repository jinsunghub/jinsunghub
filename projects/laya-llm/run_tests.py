import os
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('LAYA_RESUME_KIT',str(ROOT))
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
