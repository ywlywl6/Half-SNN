# Experimental Settings

QAT Half-SNN training recipe on ImageNet-1K.

| Backbone | K | LR | WD | Epochs |
| --- | ---: | ---: | ---: | ---: |
| ResNet18MS | 1 | 0.02 | 0 | 80 |
| ResNet18MS | 2 | 0.005 | 0 | 80 |
| ResNet18MS | 4 | 0.0025 | 1e-4 | 80 |
| ResNet18MS | 8, 16 | 0.0025 | 1e-4 | 60 |
| ResNet34MS | 1 | 0.02 | 1e-5 | 80 |
| ResNet34MS | 2 | 0.005 | 5e-5 | 80 |
| ResNet34MS | 4 | 0.0025 | 1e-4 | 80 |
| ResNet34MS | 8, 16 | 0.0025 | 2e-4 | 60 |
| ResNet50MS | 1 | 0.02 | 0 | 60 |
| ResNet50MS | 2 | 0.005 | 0 | 60 |
| ResNet50MS | 4 | 0.0025 | 1e-5 | 60 |
| ResNet50MS | 8, 16 | 0.00125 | 2e-4 | 40 |
