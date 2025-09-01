import tensorflow as tf
import tensorflow.keras.layers as layers
import tensorflow.keras.models as models
import numpy as np
import cv2

class LoadFrame:
    def __init__(self, video_source: str):
        self.video_source = video_source
        self.cap = cv2.VideoCapture(video_source)

    def __iter__(self):
        return self

    def __next__(self):
        ret, frame = self.cap.read()
        if not ret:
            self.cap.release()
            raise StopIteration
        return frame

class PoseEstimator:
    def __init__(self, input_shape=(224, 224, 3)):
        self.model = self._build_model(input_shape)

    def _build_model(self, input_shape):
        model = models.Sequential([
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(3)  # ロール・ピッチ・ヨー
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def train(self, images, labels, epochs=10, batch_size=32):
        # images: (num_samples, H, W, 3), labels: (num_samples, 3)
        self.model.fit(images, labels, epochs=epochs, batch_size=batch_size)

    def predict(self, image):
        # image: (H, W, 3)
        image = np.expand_dims(image, axis=0)
        return self.model.predict(image)[0]
    
if __name__ == "__main__":
    dummy_images = np.random.rand(10, 224, 224, 3).astype(np.float32)
    dummy_labels = np.random.rand(10, 3).astype(np.float32)  # roll, pitch, yaw

    estimator = PoseEstimator()
    estimator.train(dummy_images, dummy_labels, epochs=1)
    test_img = np.random.rand(224, 224, 3).astype(np.float32)
    pose = estimator.predict(test_img)
    print("推定された姿勢 (roll, pitch, yaw):", pose)