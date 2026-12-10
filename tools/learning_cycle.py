"""Run one explicitly requested self-play, training and evaluation cycle."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning.pipeline import main
if __name__=='__main__':main()
