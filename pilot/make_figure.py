import numpy as np, warnings, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spsvm_pilot_kernel import KSeqSVM
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
plt.rcParams.update({"font.size":9,"font.family":"serif"})
X,y=make_classification(n_samples=1500,n_features=150,n_informative=20,n_redundant=30,
    n_clusters_per_class=3,class_sep=1.0,flip_y=0.02,random_state=0)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.3,stratify=y,random_state=1)
sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
P=PCA(2).fit(Xtr).transform(Xte); Z=KSeqSVM(10,2).fit(Xtr,ytr).transform(Xte)
fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
for a,E,t in [(ax[0],P,"(a) PCA to 2D (unsupervised)"),(ax[1],Z,"(b) kernel sequential SVM, 2D")]:
    for c,col,lab in [(0,"#6A2C82","class 0"),(1,"#C81A38","class 1")]:
        a.scatter(E[yte==c,0],E[yte==c,1],s=5,alpha=.55,color=col,label=lab,lw=0)
    a.set_title(t,fontsize=9); a.set_xticks([]); a.set_yticks([])
ax[1].set_xlabel("stage score $f_T$"); ax[1].set_ylabel("orthogonal direction"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
ax[0].legend(frameon=False,fontsize=7.5,markerscale=2)
fig.tight_layout(); fig.savefig("fig_seq.pdf"); print("ok")
