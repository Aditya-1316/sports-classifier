import joblib
import json
import numpy as np
import base64
import cv2
from wavelet import w2d

__class_name_to_number = {}
__class_number_to_name = {}

__model = None


def classify_image(image_base64_data, file_path=None):
    imgs = get_cropped_image_if_2_eyes(file_path, image_base64_data)

    # FIX 1: Guard against empty result when no face with 2 eyes is detected
    if not imgs:
        return [{"error": "No face with 2 eyes detected. Please try a clearer image with a visible face."}]

    result = []
    for img in imgs:
        scalled_raw_img = cv2.resize(img, (32, 32))
        img_har = w2d(img, 'db1', 5)
        scalled_img_har = cv2.resize(img_har, (32, 32))
        combined_img = np.vstack((
            scalled_raw_img.reshape(32 * 32 * 3, 1),
            scalled_img_har.reshape(32 * 32, 1)
        ))

        len_image_array = 32 * 32 * 3 + 32 * 32
        final = combined_img.reshape(1, len_image_array).astype(float)

        # predict_proba returns probabilities ordered by model.classes_,
        # which reflects sklearn's internal class ordering (often alphabetical)
        # and is NOT guaranteed to match our class_dictionary numbering.
        # We must remap the raw probabilities so that index 0 = lionel_messi,
        # index 1 = maria_sharapova, etc. — exactly matching class_dictionary.
        raw_proba = __model.predict_proba(final)[0]         # shape: (n_classes,)
        model_classes = __model.classes_                     # e.g. [0, 1, 2, 3, 4] or reordered

        # Build a probability list ordered by class_dictionary (0..n-1)
        n_classes = len(__class_name_to_number)
        ordered_proba = [0.0] * n_classes
        for model_idx, class_num in enumerate(model_classes):
            ordered_proba[class_num] = round(float(raw_proba[model_idx]) * 100, 2)

        result.append({
            'class': class_number_to_name(__model.predict(final)[0]),
            'class_probability': ordered_proba,
            'class_dictionary': __class_name_to_number
        })

    return result


def class_number_to_name(class_num):
    return __class_number_to_name[class_num]


def load_saved_artifacts():
    print("loading saved artifacts...start")
    global __class_name_to_number
    global __class_number_to_name

    with open("./artifacts/class_dictionary.json", "r") as f:
        __class_name_to_number = json.load(f)
        __class_number_to_name = {v: k for k, v in __class_name_to_number.items()}

    global __model
    if __model is None:
        with open('./artifacts/saved_model.pkl', 'rb') as f:
            __model = joblib.load(f)

    # Print model's internal class order so you can verify it matches class_dictionary
    print("Model internal class order (model.classes_):", __model.classes_)
    print("Our class_dictionary:", __class_name_to_number)
    print("loading saved artifacts...done")


def get_cv2_image_from_base64_string(b64str):
    """
    Converts a base64 encoded image string to an OpenCV image.
    Handles both raw base64 strings and data URI format (data:image/jpeg;base64,...).
    credit: https://stackoverflow.com/questions/33754935/read-a-base-64-encoded-image-from-memory-using-opencv-python-library
    """
    # FIX 2: Handle both raw base64 and data URI format to prevent IndexError
    if ',' in b64str:
        encoded_data = b64str.split(',')[1]
    else:
        encoded_data = b64str  # Already raw base64, use as-is

    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def get_cropped_image_if_2_eyes(image_path, image_base64_data):
    face_cascade = cv2.CascadeClassifier('./opencv/haarcascades/haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('./opencv/haarcascades/haarcascade_eye.xml')

    if image_path:
        img = cv2.imread(image_path)
    else:
        img = get_cv2_image_from_base64_string(image_base64_data)

    # FIX 3: Guard against None image (corrupt/invalid input) to prevent cv2.cvtColor crash
    if img is None:
        print("Error: Could not decode image. The image may be corrupt or in an unsupported format.")
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    cropped_faces = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        if len(eyes) >= 2:
            cropped_faces.append(roi_color)

    return cropped_faces


def get_b64_test_image_for_virat():
    with open("b64.txt") as f:
        return f.read()


if __name__ == '__main__':
    load_saved_artifacts()
    print(classify_image(get_b64_test_image_for_virat(), None))

    # print(classify_image(None, "./test_images/federer1.jpg"))
    # print(classify_image(None, "./test_images/federer2.jpg"))
    # print(classify_image(None, "./test_images/virat1.jpg"))
    # print(classify_image(None, "./test_images/virat2.jpg"))
    # print(classify_image(None, "./test_images/virat3.jpg"))
    # print(classify_image(None, "./test_images/serena1.jpg"))
    # print(classify_image(None, "./test_images/serena2.jpg"))
    # print(classify_image(None, "./test_images/sharapova1.jpg"))