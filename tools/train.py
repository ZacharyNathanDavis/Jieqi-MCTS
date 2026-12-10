"""Train SP1-compatible candidates from the public self-play dataset."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning.train import main
if __name__=='__main__':main()
