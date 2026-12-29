from chapter05 import cheapest_basket,gradient_descent
def test_basket(): assert cheapest_basket([("A",35,5,True),("B",34,8,True),("C",31,12,False)])==("A",40)
def test_gd(): assert gradient_descent()[0]==(1,0.6,5.76)
