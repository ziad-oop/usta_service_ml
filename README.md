# Usta (أسطى) -- AI-Powered Service Classification App

Usta is a Flutter application connected to a Python Flask API. It helps
users describe a home maintenance problem in Arabic and uses a machine
learning model to predict the most relevant service category.

The user can also select a service manually.

## Features

-   Arabic text input for describing a maintenance problem.
-   Machine learning prediction of the most suitable service.
-   Supported service categories:
    -   سباكة (Plumbing)
    -   كهرباء (Electrical)
    -   تكييف (Air Conditioning)
-   Prediction confidence score and ranked scores for all service
    categories from the API.
-   Manual service selection in the Flutter interface.
-   Flask REST API for communication between the mobile application and
    the ML model.

## Project Architecture

``` text
Usta/
├── app.py
├── train_service_classifier.py
├── service_model.joblib
├── usta_service_dataset.csv
└── Flutter project/
    └── lib/
        └── main.dart
```

Keep `app.py` and `service_model.joblib` in the same directory. The
training script expects `usta_service_dataset.csv` in its own directory.

## Machine Learning Model

The project uses a text classification pipeline built with:

-   **TF-IDF Vectorizer** to convert text into numerical features.
-   **Character n-grams (2--5)** to help the model learn patterns in
    words.
-   **Logistic Regression** to classify the problem description.

The training script uses `GroupShuffleSplit` to separate training and
testing data by the `group` column. This helps prevent descriptions
belonging to the same original problem from appearing in both sets.

After evaluation, the script trains the final model on the full dataset
and saves it as `service_model.joblib`.

### Dataset

The dataset file is `usta_service_dataset.csv` and contains these
columns:

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `description`                       Arabic description of the
                                      maintenance problem

  `service`                           Correct service category

  `group`                             Identifier used to keep related
                                      descriptions together during
                                      splitting
  -----------------------------------------------------------------------

The supplied dataset contains 1,716 rows:

  Service     Number of rows
  --------- ----------------
  سباكة                  582
  كهرباء                 576
  تكييف                  558

## Requirements

### Python

Install Python, then install the required packages:

``` bash
pip install flask joblib pandas scikit-learn
```

### Flutter

Make sure Flutter and Dart are installed. The Flutter application uses
the `http` package:

``` bash
flutter pub get
```

If the package is not already listed in `pubspec.yaml`, add it:

``` bash
flutter pub add http
```

## Running the Backend

1.  Open a terminal in the directory containing `app.py` and
    `service_model.joblib`.
2.  Install the Python requirements.
3.  Start the Flask server:

``` bash
python app.py
```

The server listens on port `5000` and binds to `0.0.0.0`.

To check that the API is running, open:

``` text
http://127.0.0.1:5000/
```

The root endpoint returns a status message and the service classes known
by the model.

## API Endpoints

### `GET /`

Checks whether the API is running.

Example response:

``` json
{
  "message": "Usta API is working",
  "services": ["..."]
}
```

The actual service values are taken from the loaded model.

### `POST /predict`

Predicts a service category from a problem description.

**Request header:**

``` text
Content-Type: application/json
```

**Request body:**

``` json
{
  "description": "الحوض بيسرب والمية على الأرض"
}
```

**Successful response:**

``` json
{
  "service": "سباكة",
  "confidence": 0.85,
  "is_confident": true,
  "scores": [
    {
      "service": "سباكة",
      "confidence": 0.85
    }
  ]
}
```

The values above are illustrative; actual predictions and confidence
scores depend on the model and input.

The API sorts the service scores from highest to lowest. It considers a
prediction confident when its probability is at least `0.60`.

**Validation:** descriptions shorter than 5 characters receive HTTP
`400` with an error message.

## Connecting Flutter to Flask

The API URL is configured near the top of `main.dart`:

``` dart
const String apiUrl = 'http://127.0.0.1:5000';
```

Use the appropriate address for your run environment:

  ------------------------------------------------------------------------
  Environment                         API URL
  ----------------------------------- ------------------------------------
  Flutter Web or desktop on the same  `http://127.0.0.1:5000`
  computer                            

  Android Emulator                    `http://10.0.2.2:5000`

  Physical Android phone              `http://YOUR_COMPUTER_LAN_IP:5000`
  ------------------------------------------------------------------------

For a physical phone, connect the phone and computer to the same
network, find the computer's local IPv4 address, and replace
`YOUR_COMPUTER_LAN_IP` with that address. Make sure the firewall allows
the connection on port `5000`.

For example:

``` dart
const String apiUrl = 'http://192.168.1.5:5000';
```

The example IP is only illustrative. Use your computer's actual local IP
address.

Start the Flask backend before testing the Flutter application.

## Running the Flutter App

Open a terminal in the Flutter project directory:

``` bash
flutter pub get
flutter run
```

Make sure the `apiUrl` value in `main.dart` matches the device or
emulator you are using.

## Retraining the Model

If you update the dataset and want to train a new model:

1.  Put the updated `usta_service_dataset.csv` beside
    `train_service_classifier.py`.
2.  Activate your Python environment, if you use one.
3.  Run:

``` bash
python train_service_classifier.py
```

The script prints the dataset information, test accuracy, and
classification report. It then trains on all available rows and saves
the resulting model as:

``` text
service_model.joblib
```

Restart the Flask server after replacing the model so the API loads the
updated file.

## Important Notes

-   The Flask API must be running for AI-based predictions to work.
-   The Flutter app and Flask API must be able to reach each other over
    the network.
-   `127.0.0.1` refers to the device itself. It is not the computer's
    address when the app runs on an Android emulator or physical phone.
-   The confidence threshold is currently set to `0.60` in `app.py`.
-   A confidence score is the model's estimated probability, not a
    guarantee that the prediction is correct.
-   The API returns `is_confident`, but the current Flutter screen
    displays the predicted service and does not display the confidence
    scores.
-   The current Flutter screen also allows users to select one of the
    three supported services manually.

## Technologies Used

-   Python
-   Flask
-   scikit-learn
-   TF-IDF
-   Logistic Regression
-   Pandas
-   Joblib
-   Flutter
-   Dart
-   HTTP / REST API

## License

No license is specified in the supplied project files. Add a license
before distributing the project if you intend to make its reuse terms
explicit.
