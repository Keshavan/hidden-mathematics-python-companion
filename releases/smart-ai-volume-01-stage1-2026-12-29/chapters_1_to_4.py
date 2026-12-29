"""Smart AI Volume 1 Stage 1 companion, Chapters 1 to 4. Tested examples."""
import statistics as s
import numpy as np

def chapter1():
    a=np.array([2.,1.]); b=np.array([1.,3.])
    X=np.array([[2.,0.],[0.,1.],[-2.,0.],[0.,-1.]])
    return float(a@b), float(np.linalg.norm(a)), np.cov(X,rowvar=False,bias=True)

def chapter2():
    w=0.0; out=[]
    for step in range(1,6):
        w=w-0.1*2*(w-3); out.append((step,round(w,4),round((w-3)**2+1,4)))
    return out

def chapter3():
    prior=0.01; sensitivity=0.99; false_positive=0.05
    return round(sensitivity*prior/(sensitivity*prior+false_positive*(1-prior)),4)

def chapter4():
    A=[10,12,11,13,12]; B=[8,9,10,9,9]
    se=(s.variance(A)/5+s.variance(B)/5)**0.5
    return s.mean(A), s.mean(B), round((s.mean(A)-s.mean(B))/se,3)

if __name__=="__main__":
    print(chapter1()); print(chapter2()); print(chapter3()); print(chapter4())
