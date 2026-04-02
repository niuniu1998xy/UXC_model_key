This repository contains the core code for the article “An end-to-end deep learning model incorporating ultrasound and radiographic images for predicting radiographic progression of knee osteoarthritis in people with knee pain.”

The input data must be organized into a multimodal format consisting of seven types of ultrasound images, two types of radiographic images, and clinical data. For detailed information, please refer to the original article.

The experiments were conducted using the following environment:

python=3.9.23

matplotlib==3.9.4

numpy==2.0.2

pandas==2.3.2

scikit-learn==1.6.1

shap==0.49.1

timm==1.0.19

torch==2.7.0.dev20250305+cu128

torchvision==0.22.0.dev20250306+cu128

With reference to the multimodal joint learning strategy proposed by Qiu et al. (code: https://github.com/qzf0320/MDL-Net), we modified the model to adapt to our input format. Other input configurations would require additional modifications.
