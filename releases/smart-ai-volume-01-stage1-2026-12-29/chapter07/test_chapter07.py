from chapter07 import has_leakage,shrinkage
def test_leak(): assert has_leakage({1,2},{3}) is False and has_leakage({1,2},{2}) is True
def test_shrink(): assert shrinkage()==[(0,2.0),(1,1.0),(3,0.5),(9,0.2)]
