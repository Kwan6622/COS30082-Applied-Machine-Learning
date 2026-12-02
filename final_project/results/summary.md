# Results summary

## Face verification (verification_pairs_val.txt)

| Model | AUC Cosine similarity | AUC Euclidean (raw) | AUC Euclidean (L2-normalised) | Val acc | Test acc | Best epoch | Train min |
|---|---|---|---|---|---|---|---|
| Classification (softmax CE) | 0.9459 | 0.8941 | 0.9459 | 0.8011 | 0.8015 | 12 | 39 |
| Metric learning (triplet) | 0.8865 | 0.8860 | 0.8860 | nan | nan | 12 | 52 |
| ArcFace (additive angular margin) | 0.8776 | 0.8642 | 0.8776 | 0.1800 | 0.1700 | 8 | 52 |

Deployed model: **Classification (softmax CE)**, cosine threshold 0.393 (FPR<=1%); (Youden J: TPR 0.879, FPR 0.115); TPR@FPR=1%: 0.536

## Emotion

Test accuracy: 0.7205

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| angry | 0.660 | 0.640 | 0.649 | 491 |
| disgust | 0.745 | 0.745 | 0.745 | 55 |
| fear | 0.635 | 0.553 | 0.591 | 528 |
| happy | 0.915 | 0.886 | 0.901 | 879 |
| neutral | 0.655 | 0.738 | 0.694 | 626 |
| sad | 0.557 | 0.591 | 0.574 | 594 |
| surprise | 0.842 | 0.834 | 0.838 | 416 |

## Liveness

Test accuracy: 0.9911
Test AUC 0.9998, APCER 0.0111, BPCER 0.0046, ACER 0.0078

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| spoof | 0.998 | 0.989 | 0.993 | 3519 |
| real | 0.978 | 0.995 | 0.987 | 1749 |