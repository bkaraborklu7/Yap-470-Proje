"""Re-runs kNN, logistic regression and linear SVM on the frozen ResNet18 embeddings
with the shared split (SEED = 470) and writes per-class test F1 (Table IV, interim report).

Usage: python repro_classical.py --npz tomato_embeddings.npz
The .npz file is produced by units/U2/231401006_U2.ipynb (X: 16011x512, y, classes).
"""
import argparse, json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

SEED = 470
ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="tomato_embeddings.npz")
ap.add_argument("--out", default="perclass_classical.json")
args = ap.parse_args()

z = np.load(args.npz, allow_pickle=True)
X, y, C = z["X"], z["y"], [str(c) for c in z["classes"]]
# Shared split used by every method in the report: 70 / 10 / 20, stratified
Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=2/3, stratify=yt, random_state=SEED)
print("split:", len(ytr), len(yva), len(yte))

sc = StandardScaler().fit(Xtr)                       # fitted on training data only
Ztr, Zva, Zte = (sc.transform(a) for a in (Xtr, Xva, Xte))
pca = PCA(n_components=0.90, svd_solver="full", random_state=SEED).fit(Ztr)
Ptr, Pva, Pte = (pca.transform(a) for a in (Ztr, Zva, Zte))
print("PCA components (90% variance):", pca.n_components_)

models = {
    "kNN (k=9, scaled + PCA)": (KNeighborsClassifier(n_neighbors=9).fit(Ptr, ytr), Pva, Pte),
    "Logistic regression (C=0.01)": (LogisticRegression(C=0.01, max_iter=2000, random_state=SEED).fit(Ztr, ytr), Zva, Zte),
    "Linear SVM (C=0.01)": (LinearSVC(C=0.01, max_iter=5000, random_state=SEED).fit(Ztr, ytr), Zva, Zte),
}
out = {}
for name, (m, A, B) in models.items():
    pv, pt = m.predict(A), m.predict(B)
    row = {"val_macro_f1": round(f1_score(yva, pv, average="macro"), 4),
           "test_macro_f1": round(f1_score(yte, pt, average="macro"), 4),
           "test_acc": round(accuracy_score(yte, pt), 4),
           "test_per_class_f1": dict(zip(C, np.round(f1_score(yte, pt, average=None), 3).tolist()))}
    if hasattr(m, "predict_proba"):
        row["test_auc_ovr"] = round(roc_auc_score(yte, m.predict_proba(B), multi_class="ovr"), 4)
    out[name] = row
    print(name, {k: v for k, v in row.items() if k != "test_per_class_f1"})
json.dump(out, open(args.out, "w"), indent=1)
print("written:", args.out)
