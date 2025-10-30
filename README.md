# Anomaly Detection

## Overview

This project implements an end-to-end **unsupervised anomaly detection** system for human faces using a **Convolutional Autoencoder (CAE)**. The model is trained to **minimize pixel-wise Mean Squared Error (MSE)** when reconstructing normal face images. During testing, the **reconstruction error** between the input and its reconstruction serves as the **anomaly score** — a higher error indicates a higher likelihood of anomaly. The overall performance is evaluated using the **ROC-AUC** metric, which measures how well the model separates normal samples from anomalous ones.

![This is an image](./AE.png)
![This is an image](./ROC-AUC.png)

### Dataset Summary

- **Training Data**: ~**140,000** human face images (`64×64×3`)
- **Testing Data**: ~**20,000** images (a mixture of normal and anomalous faces; labels are hidden in the Kaggle competition)
- **Layout**

  ```
  data-bin/
    ├── trainingset.npy
    └── testingset.npy
  ```

- 📦 [data-bin.tar.gz](https://drive.google.com/file/d/1z_8QhmBBRaP4r8wTeU6K379Z1bXCM9TT/view?usp=share_link)

This work was part of the [ML2021 Spring – HW8 Kaggle Competition](https://www.kaggle.com/competitions/ml2021spring-hw8).

---

## Experiment Setup

### Model Architecture

We adopted a compact **convolutional encoder–decoder** architecture. The encoder **downsampled** the input via strided convolutions with **BatchNorm + LeakyReLU**, while the decoder mirrored it with **ConvTranspose2d** layers and ended with a **Tanh** activation.

```python
class conv_autoencoder(nn.Module):
    def __init__(self):
        super(conv_autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 66, 4, stride=2, padding=1),
            nn.BatchNorm2d(66),
            nn.LeakyReLU(0.2),
            nn.Conv2d(66, 99, 4, stride=2, padding=1),
            nn.BatchNorm2d(99),
            nn.LeakyReLU(0.2),
            nn.Conv2d(99, 132, 4, stride=2, padding=1),
            nn.BatchNorm2d(132),
            nn.LeakyReLU(0.2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(132, 99, 4, stride=2, padding=1),
            nn.BatchNorm2d(99),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(99, 66, 4, stride=2, padding=1),
            nn.BatchNorm2d(66),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(66, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```

### Hyperparameters

- **Epochs**: 3000
- **Batch Size**: 100
- **Learning Rate**: 3.3e−3
- **Optimizer**: `Adam`
- **Loss Function**: `MSELoss`

---

## Techniques Used

### Convolutional Autoencoder (CAE)

We used a **Convolutional Autoencoder** as the core model for unsupervised anomaly detection.
It learned to reconstruct normal facial images and measured deviations as anomaly scores.

### BatchNorm2d + LeakyReLU

Each convolutional layer was followed by **Batch Normalization** and **LeakyReLU**,
which improved gradient stability and accelerated convergence.

### Increased CNN Channels

We expanded the number of convolutional channels to enhance feature extraction capacity and improve reconstruction accuracy.

### Small Batch Size & More Epochs

A smaller batch size and more training epochs were adopted to achieve smoother optimization and better generalization.

### Best Checkpoint by Lowest Loss

In autoencoder-based tasks, lower reconstruction loss typically correlates with better anomaly detection performance; therefore, the checkpoint with the **lowest training loss** was saved as the final model.

---

## Results

| Metric               | Score         |
| :------------------- | :------------ |
| **Public ROC-AUC**   | **0.93989**   |
| **Private ROC-AUC**  | **0.93571**   |
| **Leaderboard Rank** | **22 / 1193** |

![This is an image](./result.png)
