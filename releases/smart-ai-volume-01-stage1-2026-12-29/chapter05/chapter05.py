"""Chapter 5 Optimisation companion. Smart AI Volume 1 Stage 2, 2026-12-29."""
def cheapest_basket(shops):
    feasible=[(name,items+fee) for name,items,fee,ok in shops if ok]
    return min(feasible,key=lambda r:r[1])
def gradient_descent(x0=0.0,lr=0.1,steps=3,target=3.0):
    x=x0; out=[]
    for i in range(steps):
        x=x-lr*2*(x-target); out.append((i+1,round(x,3),round((x-target)**2,3)))
    return out
if __name__=="__main__":
    print(cheapest_basket([("A",35,5,True),("B",34,8,True),("C",31,12,False)]))
    for row in gradient_descent(): print(*row)
