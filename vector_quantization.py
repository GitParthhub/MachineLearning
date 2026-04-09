import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from skimage import io
import matplotlib.pyplot as plt
image=io.imread("sample_image_for_vector_quantization.jpg")
pixels=image.reshape(-1,3)
model=KMeans(n_clusters=16)
model.fit(pixels)
compressed_pixels=model.cluster_centers_[model.labels_]
compressed_image=compressed_pixels.reshape(image.shape)
plt.subplot(1,2,1)
plt.title("Original image")
plt.imshow(image)
plt.subplot(1,2,2)
plt.title("Compressed image")
plt.imshow(compressed_image.astype(np.uint8))
plt.show()