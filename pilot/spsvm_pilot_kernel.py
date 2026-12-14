import numpy as np, warnings
warnings.filterwarnings("ignore")
from spsvm_pilot import SeqSVM, ortho_dirs
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import balanced_accuracy_score

class KSeqSVM:
    """Kernel sequential SVM: z_t = [cross-fitted RBF-SVM score on (z_{t-1}, block_t), 2nd orthogonal linear dir]."""
    def __init__(s,block=10,d=2): s.block,s.d=block,d
    def fit(s,X,y):
        s.stages=[]; z=None; cv=StratifiedKFold(5,shuffle=True,random_state=0)
        for i in range(0,X.shape[1],s.block):
            b=list(range(i,min(i+s.block,X.shape[1])))
            A=X[:,b] if z is None else np.hstack([z,X[:,b]])
            sc=StandardScaler().fit(A); A=sc.transform(A)
            svm=SVC(gamma="scale").fit(A,y)
            f=cross_val_predict(SVC(gamma="scale"),A,y,cv=cv,method="decision_function")
            W=ortho_dirs(A,y,s.d-1) if s.d>1 else np.zeros((A.shape[1],0))
            z=np.column_stack([f,A@W]); s.stages.append((b,sc,svm,W))
        s.clf=SVC(gamma="scale").fit(z,y); return s
    def transform(s,X):
        z=None
        for b,sc,svm,W in s.stages:
            A=X[:,b] if z is None else np.hstack([z,X[:,b]]); A=sc.transform(A)
            z=np.column_stack([svm.decision_function(A),A@W])
        return z
    def predict(s,X): return s.clf.predict(s.transform(X))

def data():
    X,y=load_breast_cancer(return_X_y=True); yield "WDBC",X,y
    X,y=make_classification(n_samples=1500,n_features=150,n_informative=20,n_redundant=30,
        n_clusters_per_class=3,class_sep=1.0,flip_y=0.02,random_state=0); yield "Synthetic-150",X,y
models={"RBF SVM, all features":lambda:SVC(gamma="scale"),
        "Linear sequential, 2D":lambda:SeqSVM(2,10),
        "Kernel sequential, 2D":lambda:KSeqSVM(10,2)}
for name,X,y in data():
    res={k:[] for k in models}
    for tr,te in StratifiedShuffleSplit(10,test_size=0.3,random_state=1).split(X,y):
        sc=StandardScaler().fit(X[tr]); Xtr,Xte=sc.transform(X[tr]),sc.transform(X[te])
        for k,f in models.items(): res[k].append(balanced_accuracy_score(y[te],f().fit(Xtr,y[tr]).predict(Xte)))
    print("==",name)
    for k,v in res.items(): print(f"  {k:28s} {100*np.mean(v):6.2f} ± {100*np.std(v):4.2f}")
