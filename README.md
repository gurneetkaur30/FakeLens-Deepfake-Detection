# FakeLens: Deepfake Detection with a Hybrid of Lightweight CNNs

FakeLens classifies face images as **Real or Fake**. It compares three lightweight ImageNet-pretrained CNNs on accuracy *and* efficiency, then fuses them into a hybrid model that beats each one alone. Grad-CAM heatmaps show which parts of the face drive each prediction.

**Headline result:** the hybrid reaches **85.55% accuracy, 85.8% F1 and 0.9349 ROC-AUC** on 2,000 unseen test images.

## Approach

![Pipeline](pipeline.png)

- **Models compared:** EfficientNetB0, MobileNetV2, Xception (ImageNet-pretrained)
- **FakeLens-Hybrid:** the three backbones run in parallel, their pooled features are concatenated, then passed through Dropout and a Dense layer for the Real/Fake output
- **Training:** 3 epochs with frozen backbones, then 2 epochs of fine-tuning the last 20 layers
- **Explainability:** Grad-CAM heatmaps plus a "face-focus %" score for every model

![Architecture](architecture.png)

## Dataset

[140k Real and Fake Faces (Kaggle)](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces), using a balanced sample of 8,000 train / 2,000 validation / 2,000 test images (50% fake in each split), resized to 224x224.

## Results (2,000 unseen test images)

| Model | Accuracy | F1 | ROC-AUC | False alarm rate | Miss rate | Params (M) | Size (MB) | Speed (ms/img) |
|---|---|---|---|---|---|---|---|---|
| EfficientNetB0 | 81.25% | 82.05% | 0.8957 | 23.2% | 14.3% | 4.05 | 27.9 | 9.95 |
| MobileNetV2 | 76.95% | 78.96% | 0.8670 | 32.6% | 13.5% | 2.26 | 19.3 | 5.19 |
| Xception | 78.75% | 77.76% | 0.8772 | 16.8% | 25.7% | 20.86 | 142.6 | 4.53 |
| **FakeLens-Hybrid** | **85.55%** | **85.80%** | **0.9349** | **16.2%** | **12.7%** | 27.17 | 189.8 | 19.16 |

*False alarm rate = real images flagged as fake. Miss rate = fake images passed as real. Speed measured on a Colab GPU.*

![Accuracy vs size](accuracy_vs_size.png)

![Confusion matrices](confusion_matrices.png)

### Key takeaways
- The hybrid has the best accuracy, F1, AUC, and both lowest error rates, but is the largest and slowest model.
- **EfficientNetB0** is the best single model, with a good accuracy-to-size balance.
- **MobileNetV2** is the lightest (2.26M parameters, 19.3 MB), a better fit for mobile or edge use.
- Model choice depends on deployment needs: accuracy-first, balanced, or mobile-first.

## Explainability (Grad-CAM)

![Grad-CAM](gradcam_grid.png)

## Evaluation guardrails
- No duplicate images between train, validation, and test splits (checked)
- Balanced classes in every split; random seed 42
- Fixed 0.5 decision threshold, not tuned on test data
- False alarms and misses reported separately for every model

## Tech Stack
Python, TensorFlow, Keras, scikit-learn, Google Colab

## How to Run
1. Open the notebook (`FakeLens.ipynb`) in Google Colab with a GPU runtime
2. Download the dataset from Kaggle: `!kaggle datasets download -d xhlulu/140k-real-and-fake-faces`
3. Run all cells

## Limitations & Future Work
- Trained and tested on a 12,000-image sample of one dataset, so results may not carry over to other datasets
- Not yet tested on unseen manipulation methods or on compressed, resized, or low-quality images
- Next steps: evaluate on additional datasets, test robustness to compression, try pruning/quantization/distillation, and validate on mobile or edge hardware

## Author
Gurneet Kaur | [LinkedIn]((https://www.linkedin.com/in/gurneetkaur430ba9249/))
