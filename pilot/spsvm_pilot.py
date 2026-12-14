import numpy as np, warnings
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")

def ortho_dirs(A, y, d, C=1.0):
    """d mutually orthogonal linear-SVM directions on A (deflation)."""
    W=[]; R=A.copy()
    for _ in range(d):
        w=LinearSVC(C=C, dual=False, max_iter=5000).fit(R,y).coef_.ravel()
        w/=np.linalg.norm(w)+1e-12
        W.append(w); R=R-np.outer(R@w,w)
    return np.array(W).T            # columns are directions in A-space (orthogonal)

class SeqSVM:
    """Sequential projection SVM: z_t = P_t^T [z_{t-1}, x_block_t], final RBF-SVM on z_T."""
    def __init__(s, d=2, block=1): s.d,s.block=d,block
    def _blocks(s,p): return [list(range(i,min(i+s.block,p))) for i in range(0,p,s.block)]
    def fit(s,X,y):
        s.stages=[]; z=None
        for b in s._blocks(X.shape[1]):
            A=X[:,b] if z is None else np.hstack([z,X[:,b]])
            sc=StandardScaler().fit(A); A=sc.transform(A)
            W=ortho_dirs(A,y,min(s.d,A.shape[1])); z=A@W
            s.stages.append((b,sc,W))
        s.clf=SVC(kernel="rbf",C=1,gamma="scale").fit(z,y); return s
    def transform(s,X):
        z=None
        for b,sc,W in s.stages:
            A=X[:,b] if z is None else np.hstack([z,X[:,b]])
            z=sc.transform(A)@W
        return z
    def predict(s,X): return s.clf.predict(s.transform(X))

class OneShot:
    def __init__(s,d=2): s.d=d
    def fit(s,X,y):
        s.W=ortho_dirs(X,y,s.d); s.clf=SVC(gamma="scale").fit(X@s.W,y); return s
    def predict(s,X): return s.clf.predict(X@s.W)

class Reduce:
    def __init__(s,kind,d=2): s.kind,s.d=kind,d
    def fit(s,X,y):
        s.r=PCA(s.d).fit(X) if s.kind=="pca" else PLSRegression(s.d).fit(X,y)
        s.clf=SVC(gamma="scale").fit(s.r.transform(X),y); return s
    def predict(s,X): return s.clf.predict(s.r.transform(X))

if __name__=="__main__":
    def data():
        X,y=load_breast_cancer(return_X_y=True); yield "WDBC (30 feats)",X,y
        X,y=make_classification(n_samples=1500,n_features=150,n_informative=20,n_redundant=30,
            n_clusters_per_class=3,class_sep=1.0,flip_y=0.02,random_state=0); yield "Synthetic (150 feats)",X,y
    
    models={
     "Linear SVM, all features":lambda:LinearSVC(dual=False,max_iter=5000),
     "RBF SVM, all features":lambda:SVC(gamma="scale"),
     "PCA-2 + RBF SVM":lambda:Reduce("pca"),
     "PLS-2 + RBF SVM":lambda:Reduce("pls"),
     "One-shot SVM dirs (2D) + RBF":lambda:OneShot(2),
     "Sequential SVM, 2D, 1 feat/stage":lambda:SeqSVM(2,1),
     "Sequential SVM, 2D, 10 feats/stage":lambda:SeqSVM(2,10),
     "Sequential SVM, 3D, 10 feats/stage":lambda:SeqSVM(3,10),
    }
    for name,X,y in data():
        print("\n==",name)
        res={k:[] for k in models}
        for tr,te in StratifiedShuffleSplit(10,test_size=0.3,random_state=1).split(X,y):
            sc=StandardScaler().fit(X[tr]); Xtr,Xte=sc.transform(X[tr]),sc.transform(X[te])
            for k,f in models.items():
                m=f().fit(Xtr,y[tr]); res[k].append(balanced_accuracy_score(y[te],np.asarray(m.predict(Xte)).ravel()>0.5 if False else m.predict(Xte)))
        for k,v in res.items(): print(f"{k:38s} {100*np.mean(v):6.2f} ± {100*np.std(v):4.2f}")
