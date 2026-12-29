"""Chapter 7 Statistical Foundations companion."""
def has_leakage(train_units,test_units): return bool(set(train_units)&set(test_units))
def shrinkage(coef=2.0,lambdas=(0,1,3,9)): return [(lam,round(coef/(1+lam),3)) for lam in lambdas]
if __name__=="__main__":
    print("leakage:",has_leakage({1,2,3,4},{5,6}))
    for lam,v in shrinkage(): print(lam,v)
