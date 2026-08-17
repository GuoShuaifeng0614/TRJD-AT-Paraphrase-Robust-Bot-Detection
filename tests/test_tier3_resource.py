from pathlib import Path
import pytest
from trjdat.attacks.tier3 import load_fillers

def test_demo_has_30_entries():
    vals=load_fillers("resources/tier3_fillers.demo.txt",30)
    assert len(vals)==30
