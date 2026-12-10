"""Collect complete, independently replayed SP1 self-play games."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning.selfplay import main
if __name__=='__main__':main()
