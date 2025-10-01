import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import numpy as np

image_path = "bong.jpg"
image = cv2.imread(image_path)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# plt.imshow(image_rgb)
# plt.axis("off")
# plt.show()

image_resized = cv2.resize(image_rgb, (224,224))

model = MobileNetV2(weights="imagenet")
TF_ENABLE_ONEDNN_OPTS=0

image_array = np.expand_dims(image_resized, axis=0)
image_array = preprocess_input(image_array)

predictions = model.predict(image_array)

print(image_array.shape)

decoded = decode_predictions(predictions, top=3)[0]

for i, (imagenet_id, label, score) in enumerate(decoded):
    print(f"{i+1}.{label}: {score*100: .2f}%")

top_label = decoded[0][1]
top_score = decoded[0][2]*100

cv2.putText(image_resized, f"{top_label}({top_score:.2f}%)",(10,20),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

plt.imshow(image_resized)
plt.axis("off")
plt.show()
