import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import pandas as pd
from PIL import Image
from geopy.geocoders import Nominatim
import webbrowser  # To open Google Maps in a browser
import cv2  # OpenCV for camera functionality

# Setting app's title, icon & layout
st.set_page_config(page_title="Landmark Recognition", page_icon="🎯")

# CSS style to hide footer, header, and main menu details
hide_st_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
</style>
"""
st.markdown(hide_st_style, unsafe_allow_html=True)

# Asia landmarks classifier model version 1 URL link
model_url = "https://tfhub.dev/google/on_device_vision/classifier/landmarks_classifier_asia_V1/1"

# Reads "landmarks_classifier_asia_V1_label_map.csv" as a pandas DataFrame
df = pd.read_csv("Landmark-Recognition/data/landmarks_classifier_asia_V1_label_map.csv")

# Creates a dict object using DataFrame id column as key and name column as values
labels = dict(zip(df.id, df.name))

# Stores the classification model
classifier = hub.KerasLayer(
    model_url, input_shape=(321, 321, 3), output_key="predictions:logits"
)


def image_processing(image):
    """
    Process the uploaded image for prediction.
    """
    original_img = Image.open(image)
    original_img = original_img.resize((321, 321))
    original_img = np.array(original_img) / 255.0
    original_img = original_img[np.newaxis]
    result = classifier(original_img)
    return labels[np.argmax(result)]


def get_map(loc):
    """
    Get the location address, latitude, and longitude for a given landmark.
    """
    geolocator = Nominatim(user_agent="Landmark")  # Nominatim geocoder for OpenStreetMap data
    location = geolocator.geocode(loc)
    return location.address, location.latitude, location.longitude


def real_time_recognition():
    """
    Real-time landmark recognition using the webcam with a click-to-capture feature.
    """
    cap = cv2.VideoCapture(0)  # Access the camera
    st.text("Opening camera for real-time recognition... Press 'Space' to capture an image. Press 'Q' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("Failed to access the camera.")
            break

        # Resize and preprocess the frame
        display_frame = frame.copy()  # For showing on OpenCV window
        resized_frame = cv2.resize(frame, (321, 321))
        normalized_frame = resized_frame.astype(np.float32) / 255.0
        normalized_frame = np.expand_dims(normalized_frame, axis=0)

        # Display the current frame
        cv2.imshow("Real-Time Landmark Recognition", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Spacebar to capture
            prediction = labels[np.argmax(classifier(normalized_frame))]
            st.text(f"Predicted Landmark: {prediction}")
            st.image(display_frame, caption=f"Captured Image - Prediction: {prediction}")

            try:
                address, latitude, longitude = get_map(prediction)
                st.write(f"Location: {address}")
                st.map(pd.DataFrame([[latitude, longitude]], columns=["lat", "lon"]))
                
                # Open directions in Google Maps
                if st.button(f"Show Directions to {prediction}"):
                    google_maps_url = f"https://www.google.com/maps/dir/?api=1&destination={latitude},{longitude}"
                    webbrowser.open(google_maps_url)
            except Exception as e:
                st.warning(f"No location details found! Error: {e}")
        elif key == ord('q'):  # Quit
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    """
    Main function for the Streamlit app.
    """
    st.header("Landmark Recognition")

    # Sidebar for user interactions
    st.sidebar.header("Features")

    real_time = st.sidebar.checkbox("Real-Time Recognition")
    if real_time:
        real_time_recognition()

    st.sidebar.write("Provide Feedback or Suggestions")
    feedback = st.sidebar.text_area("Your feedback:")
    if st.sidebar.button("Submit Feedback"):
        st.sidebar.success("Thank you for your feedback!")

    uploaded_file = st.file_uploader("Choose your Image", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        st.image(uploaded_file, use_container_width=True)

        with st.spinner("Predicting..."):
            try:
                prediction = image_processing(uploaded_file)
                st.success(f"Predicted Landmark is: {prediction.capitalize()}")

                try:
                    address, latitude, longitude = get_map(prediction)
                    with st.expander(f"Address details of {prediction.capitalize()}", expanded=True):
                        st.text(address.replace(", ", ",\n"))

                    loc_dict = {"Latitude": latitude, "Longitude": longitude}
                    with st.expander(f"Latitude & Longitude of {prediction.capitalize()}", expanded=True):
                        st.json(loc_dict)

                    data = [[latitude, longitude]]
                    df = pd.DataFrame(data, columns=["lat", "lon"])
                    with st.expander(f"{prediction.capitalize()} on the Map 🗺️"):
                        st.map(df)

                    # Open Google Maps Directions
                    if st.button("Show Directions"):
                        google_maps_url = f"https://www.google.com/maps/dir/?api=1&destination={latitude},{longitude}"
                        webbrowser.open(google_maps_url)

                except Exception as e:
                    st.warning(f"No address found! Error: {e}")

            except Exception:
                st.warning("Invalid file!")


if __name__ == "__main__":
    main()
