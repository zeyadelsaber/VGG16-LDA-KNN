# VGG16 Features with MRMR, LDA, and KNN

MATLAB pipeline using fine-tuned VGG16 `fc7` features, MRMR feature selection, and validation-tuned LDA/KNN classifiers for TartanAir **Nature**, **Rural**, and **Urban** scenes.

| Classifier | Test accuracy |
|---|---:|
| LDA | 81.63% |
| KNN | **82.46%** |

## Run

Configure the provided dataset under `data/` or through `TARTANAIR_DATASET_ROOT`, then run:

```matlab
train_vgg16
classify_vgg16_features
```

Requires Deep Learning Toolbox, Statistics and Machine Learning Toolbox, Computer Vision Toolbox, and the VGG-16 support package.

Author: [Zeyad Elsaber](https://github.com/zeyadelsaber), University of Rome Tor Vergata.
