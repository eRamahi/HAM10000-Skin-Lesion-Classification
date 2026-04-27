# HAM10000 Skin Lesion Classification

This project focuses on **multi-class skin lesion classification** using the **HAM10000 dermoscopic image dataset**.  
The goal of this project is to compare different transfer learning architectures and identify the best-performing model for 7-class skin lesion classification.

Three deep learning models were trained and compared:

- ResNet50
- EfficientNetB0
- DenseNet121

All models were trained and evaluated using the same train/validation/test split, image size, class weighting strategy, data augmentation, and two-stage transfer learning approach.

---

## Project Overview

Skin lesion classification is an important computer vision task in medical image analysis. In this project, dermoscopic images from the HAM10000 dataset were classified into seven diagnostic categories using transfer learning.

The project compares three pretrained convolutional neural network architectures and evaluates them using multiple metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Macro ROC-AUC
- Macro PR-AUC

The best-performing model in this experiment was **ResNet50**.

---

## Dataset

This project uses the **HAM10000** dataset, which contains **10,015 dermoscopic images** from seven skin lesion categories.

The seven classes are:

| Class | Description |
|---|---|
| akiec | Actinic keratoses and intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

Due to file size and licensing considerations, the dataset is **not included** in this repository.  
Users should download the dataset from the official/public dataset source and place it under a local `data/` directory.

Dataset reference:  
Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Scientific Data.  
https://www.nature.com/articles/sdata2018161

---

## Repository Structure

```text
HAM10000-Skin-Lesion-Classification/
│
├── README.md
├── skin_lesion_classification_ham10000_model_comparison.ipynb
├── requirements.txt
├── resnet50_efficientnetb0_densenet121_ham10000_results.csv
│
├── figures/
│   ├── confusion_matrices/
│   │   ├── confusion_matrix_resnet50.png
│   │   ├── confusion_matrix_efficientnetb0.png
│   │   └── confusion_matrix_densenet121.png
│   │
│   ├── training_curves/
│   │   ├── resnet50_stage1_frozen_training.png
│   │   ├── resnet50_stage2_fine_tuning.png
│   │   ├── efficientnetb0_stage1_frozen_training.png
│   │   ├── efficientnetb0_stage2_fine_tuning.png
│   │   ├── densenet121_stage1_frozen_training.png
│   │   └── densenet121_stage2_fine_tuning.png
│   │
│   └── model_comparison/
│       └── model_comparison_metrics.png
│
└── .gitignore

---

## Methodology

The project follows a transfer learning pipeline:

1. Load HAM10000 metadata and image paths.
2. Encode the seven diagnostic classes.
3. Split the dataset into training, validation, and test sets.
4. Resize images to 224×224 pixels.
5. Apply data augmentation during training.
6. Use class weights to reduce the effect of class imbalance.
7. Train three pretrained CNN architectures:
   - ResNet50
   - EfficientNetB0
   - DenseNet121
8. Apply two-stage training:
   - Stage 1: Frozen feature extraction
   - Stage 2: Fine-tuning
9. Evaluate each model on the same test set.
10. Compare the models using multiple evaluation metrics.

---

## Training Strategy

| Setting | Value |
|---|---:|
| Image size | 224×224 |
| Batch size | 16 |
| Stage 1 epochs | 60 |
| Stage 2 epochs | 25 |
| Initial learning rate | 3e-5 |
| Fine-tuning learning rate | 5e-6 |
| Loss function | Categorical crossentropy |
| Optimizer | Adam |

ModelCheckpoint was used to save the best model weights based on validation loss, and ReduceLROnPlateau was used to reduce the learning rate when validation loss stopped improving.

---

## Results

The final comparison showed that **ResNet50 achieved the best overall performance**.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 | **0.7625** | **0.6331** | **0.7409** | **0.6616** | **0.7812** | **0.9520** | **0.7364** |
| EfficientNetB0 | 0.6667 | 0.4601 | 0.6671 | 0.5146 | 0.6996 | 0.93 | 0.63 |
| DenseNet121 | 0.6361 | 0.4304 | 0.6103 | 0.4632 | 0.6804 | 0.91 | 0.55 |

---

## Model Comparison

![Model Comparison](figures/model_comparison/model_comparison_metrics.png)

---

## Confusion Matrices

### ResNet50

![ResNet50 Confusion Matrix](figures/confusion_matrices/confusion_matrix_resnet50.png)

### EfficientNetB0

![EfficientNetB0 Confusion Matrix](figures/confusion_matrices/confusion_matrix_efficientnetb0.png)

### DenseNet121

![DenseNet121 Confusion Matrix](figures/confusion_matrices/confusion_matrix_densenet121.png)

---

## Training Curves

### ResNet50

![ResNet50 Stage 1](figures/training_curves/resnet50_stage1_frozen_training.png)

![ResNet50 Stage 2](figures/training_curves/resnet50_stage2_fine_tuning.png)

### EfficientNetB0

![EfficientNetB0 Stage 1](figures/training_curves/efficientnetb0_stage1_frozen_training.png)

![EfficientNetB0 Stage 2](figures/training_curves/efficientnetb0_stage2_fine_tuning.png)

### DenseNet121

![DenseNet121 Stage 1](figures/training_curves/densenet121_stage1_frozen_training.png)

![DenseNet121 Stage 2](figures/training_curves/densenet121_stage2_fine_tuning.png)

---

## Key Findings

- ResNet50 achieved the best overall performance among the tested models.
- EfficientNetB0 and DenseNet121 did not outperform ResNet50.
- Class imbalance affected model performance, especially for minority classes.
- Macro F1-score was used in addition to accuracy because the dataset is imbalanced.
- ResNet50 achieved the highest Macro ROC-AUC score.

---

## Future Work

Since ResNet50 achieved the best overall performance among the tested models, future work will focus on improving the ResNet50-based pipeline. Possible improvements include:

- Testing higher input resolutions such as 256×256 or 299×299
- Applying focal loss to better handle class imbalance
- Fine-tuning more ResNet50 layers with a lower learning rate
- Using stronger but medically safe data augmentation
- Applying test-time augmentation
- Exploring ensemble learning using the best-performing models
- Investigating binary classification settings such as benign vs malignant
- Adding Grad-CAM visualizations to improve interpretability

---

## Important Note

This project is intended for educational and experimental machine learning purposes only.  
It is **not** a clinical diagnosis system and should not be used for medical decision-making.

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

---

## Installation

Install the required libraries:

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn
```

Or use the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

---

## Dataset Setup

The HAM10000 dataset is not included in this repository. After downloading it, place the files in a local `data/` directory:

```text
data/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
└── HAM10000_images_part_2/
```
## Project Report

The full project report is available here:

[Download Project Report](report/HAM10000_Skin_Lesion_Classification_Report_Final.docx)
---

## References

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.  
   https://www.nature.com/articles/sdata2018161

2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.  
   https://arxiv.org/abs/1512.03385

3. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*.  
   https://arxiv.org/abs/1905.11946

4. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.  
   https://arxiv.org/abs/1608.06993

5. TensorFlow Keras Applications Documentation.  
   https://keras.io/api/applications/

   ---

## Author

**Ihab Al Ramahi**  
Software Engineering Graduate | MSc Student in Artificial Intelligence and Data Science  
Interested in Machine Learning, Deep Learning, Computer Vision, and Medical AI.

GitHub: [eRamahi](https://github.com/eRamahi)
LinkedIn: [Ihab Al Ramahi](https://www.linkedin.com/in/ihab-ramahi)