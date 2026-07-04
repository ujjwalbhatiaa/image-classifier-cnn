# Model Report — Fashion-MNIST CNN

**Test accuracy: 90.38%** (9038/10000 correct on the held-out 10,000-image test set)

Trained for 15 epochs. Best validation accuracy: 91.00% (epoch 13).


## Per-class precision / recall / F1

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| T-shirt/top | 0.836 | 0.883 | 0.859 | 1000 |
| Trouser | 0.997 | 0.968 | 0.982 | 1000 |
| Pullover | 0.843 | 0.886 | 0.864 | 1000 |
| Dress | 0.874 | 0.921 | 0.897 | 1000 |
| Coat | 0.826 | 0.872 | 0.848 | 1000 |
| Sandal | 0.981 | 0.970 | 0.975 | 1000 |
| Shirt | 0.788 | 0.644 | 0.709 | 1000 |
| Sneaker | 0.938 | 0.976 | 0.956 | 1000 |
| Bag | 0.989 | 0.967 | 0.978 | 1000 |
| Ankle boot | 0.964 | 0.951 | 0.957 | 1000 |
| **macro avg** | **0.903** | **0.904** | **0.903** | 10000 |

## Figures

![Training curves](figures/training_curve.png)

![Confusion matrix](figures/confusion_matrix.png)

![Misclassified examples](figures/misclassified.png)


## Notes

- Most common confusion: **Shirt** mistaken for **T-shirt/top** (137 test images) — expected, since these are visually similar upper-body garments in the dataset.
- Test accuracy (90.38%) vs. best validation accuracy (91.00%) are close, indicating the model generalizes rather than having overfit to the validation split.
