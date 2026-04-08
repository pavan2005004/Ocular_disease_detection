import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Ocular Disease Detection", layout="wide")

st.title("Eye Disease Detection")
st.write("Upload a retinal image to detect possible eye diseases using a deep learning model.")

# ---------------- CUSTOM LAYERS ---------------- #

from tensorflow.keras.layers import Layer, Dense, Conv2D, Multiply, Permute, Reshape
import tensorflow.keras.backend as K


class ChannelAttention(Layer):
    def __init__(self, channels, reduction_ratio=16, **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.channels = channels
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        self.mlp = tf.keras.Sequential([
            Dense(self.channels // self.reduction_ratio, activation='relu'),
            Dense(self.channels, activation='sigmoid')
        ])

    def call(self, x):
        batch, height, width, channels = K.int_shape(x)

        x_permuted = Permute((3,1,2))(x)
        x_permuted = Reshape((channels, height * width))(x_permuted)

        x_squeezed = tf.reduce_mean(x_permuted, axis=-1)

        channel_attention = self.mlp(x_squeezed)
        channel_attention = Reshape((1,1,channels))(channel_attention)

        return channel_attention


class SpatialAttention(Layer):
    def __init__(self, channels, reduction_ratio=16, **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)
        self.channels = channels
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        self.conv1 = Conv2D(self.channels // self.reduction_ratio, 7, padding='same', activation='relu')
        self.conv2 = Conv2D(1, 7, padding='same', activation='sigmoid')

    def call(self, x):
        spatial_attention = self.conv1(x)
        spatial_attention = self.conv2(spatial_attention)
        return spatial_attention


class GAM(Layer):
    def __init__(self, reduction_ratio=16, **kwargs):
        super(GAM, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        channels = input_shape[-1]
        self.channel_attention = ChannelAttention(channels, self.reduction_ratio)
        self.spatial_attention = SpatialAttention(channels, self.reduction_ratio)

    def call(self, x):
        channel_att = self.channel_attention(x)
        x = Multiply()([x, channel_att])

        spatial_att = self.spatial_attention(x)
        x = Multiply()([x, spatial_att])

        return x


# ---------------- LOAD MODEL ---------------- #

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "model.keras",
        custom_objects={
            "ChannelAttention": ChannelAttention,
            "SpatialAttention": SpatialAttention,
            "GAM": GAM
        },
        compile=False
    )
    return model


model = load_model()

# ---------------- GRAD-CAM FUNCTION ---------------- #

def generate_gradcam(img_array, model):

    base_model = model.get_layer("efficientnetv2-s")
    last_conv_layer = base_model.get_layer("top_conv")

    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        loss = tf.gather(predictions[0], pred_index)

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap)

    return heatmap.numpy()


# ---------------- CLASS NAMES ---------------- #

class_names = [
    "AMD",
    "Cataract",
    "Diabetes",
    "Glaucoma",
    "Hypertension",
    "Myopia",
    "Normal",
    "Other"
]

# ---------------- FILE UPLOAD ---------------- #

uploaded_file = st.file_uploader("Upload Retina Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    col1, col2 = st.columns(2)

    image = Image.open(uploaded_file)
    img = np.array(image)

    with col1:
        st.subheader("Uploaded Retina Image")
        st.image(img, width=450)

    # -------- PREPROCESSING -------- #

    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img,(224,224))

    # Optional smoothing for better GradCAM
    img_resized = cv2.GaussianBlur(img_resized, (3,3), 0)

    img_array = np.expand_dims(img_resized, axis=0)

    # -------- PREDICTION -------- #

    prediction = model.predict(img_array)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction)*100

    with col2:
        st.subheader("Prediction Result")
        st.success(f"Predicted Disease: {class_names[class_index]}")
        st.info(f"Confidence: {confidence:.2f}%")

        st.subheader("Prediction Probability")

        fig, ax = plt.subplots()
        ax.barh(class_names, prediction[0])
        ax.set_xlabel("Probability")
        ax.set_title("Disease Probability Distribution")
        st.pyplot(fig)

    # -------- GRAD-CAM -------- #

    st.subheader("Grad-CAM Visualization")

    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

    heatmap = generate_gradcam(img_tensor, model)

    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = cv2.GaussianBlur(heatmap,(15,15),0)

    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    display_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(display_img, 0.6, heatmap, 0.4, 0)

    col3, col4, col5 = st.columns(3)

    with col3:
        st.image(display_img, caption="Original", width=250)

    with col4:
        st.image(heatmap, caption="Heatmap", width=250)

    with col5:
        st.image(overlay, caption="Grad-CAM Overlay", width=250)

st.markdown("---")
st.write("Developed using EfficientNet + GAM Attention + Grad-CAM")