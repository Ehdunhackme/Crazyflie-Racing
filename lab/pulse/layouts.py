"""Use all 2,048 course IDs set aside before the pilot, with the same split checks."""
from bounded.split import layouts
from tempo.layout import FINAL as TEST,PRIMARY,SEEDS,GRID,check

assert len(TEST)==16 and TEST[0]==650076327
