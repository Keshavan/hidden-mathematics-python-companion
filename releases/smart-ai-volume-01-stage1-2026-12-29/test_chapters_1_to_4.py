from chapters_1_to_4 import chapter1,chapter2,chapter3,chapter4
import numpy as np
def test_all():
    dot,norm,cov=chapter1(); assert dot==5.0; assert abs(norm-2.2360679)<1e-6; assert np.allclose(cov,[[2,0],[0,.5]])
    assert chapter2()[-1]==(5,2.017,1.9664)
    assert chapter3()==0.1667
    assert chapter4()==(11.6,9,4.333)
if __name__=="__main__":
    test_all(); print("4 chapter tests passed")
