# Tomato Leaf Disease Classification: Classical Learners on Frozen CNN Embeddings versus Full Fine-Tuning

Code for the BİL/YAP 470 (Machine Learning, Fall 2026, TOBB ETÜ) final report by Berat Karabörklü (231401006).

All methods use the same stratified 70/10/20 split of the PlantVillage tomato subset
(16,011 images, 10 classes; 11,207 / 1,601 / 3,203 images) with `SEED = 470`,
and are compared by macro-averaged F1.

## Data

PlantVillage, tomato subset, from Kaggle: <https://www.kaggle.com/datasets/emmarex/plantdisease>
(Hughes and Salathé, 2015, CC BY-SA 3.0). Download the archive and keep the ten `Tomato*` folders.
The data is not included in this repository.

`tomato_embeddings.npz` (512-dimensional ImageNet ResNet18 embeddings of all 16,011 images, in `ImageFolder` order)
is created by `units/U2/231401006_U2.ipynb` and reused by U2–U10.

## Shared split

```python
from sklearn.model_selection import train_test_split
idx = np.arange(len(y))
i_tr, i_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=470)
i_va, i_te = train_test_split(i_tmp, test_size=2/3, stratify=y[i_tmp], random_state=470)
```

Scalers and PCA are fitted on the training set only; model selection uses the validation set;
each final model is scored on the test set once.

## Repository layout

```
units/U2 ... units/U10   weekly notebooks (run on Colab, outputs kept) and the submitted part_b_form.json
units/U7                 also results.json, predictions.csv and the hand calculation (course data, Part A)
final/                   final_rapor_ek.ipynb (ResNet18 re-run, per-class F1, Grad-CAM, near-duplicates)
                         confusion_test.json (test confusion matrix from that notebook)
scripts/                 repro_classical.py, report_figures.py
```

## Where each result comes from

| Report item | Source |
|---|---|
| Embeddings, kNN (Table I) | `units/U2/231401006_U2.ipynb` |
| Logistic regression | `units/U3/231401006_U3.ipynb` |
| Decision tree | `units/U4/231401006_U4.ipynb` |
| Random forest, gradient boosting | `units/U5/231401006_U5.ipynb` |
| Linear and RBF SVM | `units/U6/231401006_U6.ipynb` |
| MLP 512-128-64-10 | `units/U7/231401006_U7.ipynb` |
| MLP heads, ResNet18 fine-tuning (Table II, Fig. 2) | `units/U8/231401006_U8.ipynb`, Part B |
| Deep-method plan | `units/U9/231401006_U9.ipynb`, Part B |
| All-methods table (Table III), clustering (k-means, Ward, ARI, NMI) | `units/U10/231401006_U10.ipynb`, Part B |
| Per-class F1 of kNN, LR, linear SVM (Table IV) | `scripts/repro_classical.py` |
| ResNet18 re-run: per-class F1, confusion matrix (Fig. 3), Grad-CAM (Fig. 4), near-duplicate check (Fig. 5) | `final/final_rapor_ek.ipynb` |
| Fig. 1–3 | `scripts/report_figures.py` |

Each unit folder's `part_b_form.json` is the form submitted for that week; the numbers in the report were checked against these files.

## How to reproduce

1. Notebooks run on Google Colab (U8 and `final_rapor_ek.ipynb` need a GPU; the others run on CPU).
   The Part B cells read the tomato images or `tomato_embeddings.npz` from `/content` or Google Drive; adjust the path at the top of the cell.
2. Classical per-class scores:
   `python scripts/repro_classical.py --npz tomato_embeddings.npz`
3. Figures (from the repository root): `python scripts/report_figures.py`.
   Fig. 4 and 5 are written by `final/final_rapor_ek.ipynb` to its output folder.

Software: Python 3, PyTorch / torchvision, scikit-learn, NumPy, pandas, matplotlib, SciPy.

## Note on reproducibility

Re-running the U8 fine-tuning in `final/final_rapor_ek.ipynb` with the same seed on a newer Colab PyTorch build gave
validation / test macro F1 of 0.9863 / 0.9908 instead of 0.9894 / 0.9900 (GPU kernels are not bit-identical across versions).
The report's main tables use the U8 run; Fig. 3–5 use the re-run model.
The classical results reproduce exactly, except logistic regression (0.9246 vs 0.9247 test macro F1, scikit-learn 1.6.1 vs 1.9.1).

## AI use

Claude (Anthropic) was used to help write and check code and the report; see Section X of the report.
