"""Chapter 8 Model Evaluation companion."""
def metrics(tp,fn,fp,tn):
    acc=(tp+tn)/(tp+fn+fp+tn); prec=tp/(tp+fp); rec=tp/(tp+fn)
    f1=2*prec*rec/(prec+rec); spec=tn/(tn+fp)
    return tuple(round(v,3) for v in (acc,prec,rec,f1,spec))
if __name__=="__main__":
    print(*metrics(40,10,15,35)[:4])
