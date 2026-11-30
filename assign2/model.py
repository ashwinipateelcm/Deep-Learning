from torchvision import models

def build_model():
    model = models.mobilenet_v2(num_classes=10)
    model.features[0][0].stride = (1, 1)
    return model

