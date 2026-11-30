# On-Device Training for Window Event Detection

## Overview of the Project

We will investigate whether an Arduino Nano 33 BLE Sense mounted on a fixed window frame can learn to recognize how the window is being used using its IMU and microphone. The board will classify short recordings into four initial categories: opening, closing, knocking on the windowpane, and background activity. The background class will include both quiet periods and everyday sounds while the window is left alone.

Our primary objective is to train and evaluate a window event classifier on the Arduino device. If time permits, we will also explore federated learning across boards mounted on different windows.

## Task 1: Data Collection

We will mount the Arduino on the fixed frame and record the vibrations and sounds produced when the window is opened, closed, or knocked on. We will begin with a short recording to check whether the sensors capture gentle opening and closing movements and whether a firm close can be distinguished from a single knock. We will use these recordings to refine the class definitions and choose a suitable recording duration before collecting the full dataset.

For the main dataset, several people will perform each action at different speeds and force levels. Both gentle and forceful closures will be labeled as closing. Background recordings will include silence, conversation, and footsteps. We will use an Arduino program to collect the sensor readings and transfer them over USB for labeling and storage. Each recording will retain its window and session identifiers. We will reserve entire sessions for testing so that segments from the same recording session do not appear in both the training and test sets.

### Technical questions

- Weak signals at the fixed frame. Gentle opening and closing movements may produce little vibration at the mounting point. We will examine these events during the pilot and check whether audio provides information that the IMU misses.

- Segmenting and labeling continuous recordings. A single recording may contain several window events, and brief vibration bursts can make them difficult to mark in real time. We will review the pilot recordings to decide how to segment and label each event, with manual annotation on the sensor timeline as an initial option.

## Task 2: On-Device Training and Inference

We will start with a small classifier that uses features such as peak acceleration and audio energy. The pilot recordings will help us decide whether to use IMU features, audio features, or a combination of both. We may first test feature extraction and training on a PC to check that the inputs capture differences between the classes.

We will then implement the training loop on the Arduino. For each labeled example, the board will extract the selected features, make a prediction, and use the known label to update the classifier weights. After training, the board will use the learned weights to classify recordings from the held-out sessions. We will select the final feature set and model size based on recognition performance, training time, and memory use on the board.

Once single-board training is working, we will explore federated learning if time permits. We will investigate whether boards installed on different window frames can learn from one another through direct communication and whether this improves recognition compared with training each board independently.

### Technical questions

- Limited resources for training. Feature extraction and weight updates must fit within the Arduino’s available memory. We will measure resource use early and reduce the feature set or model size if needed.

- Time required for board-to-board learning. Direct communication adds implementation and testing work. We will complete the single-board training demonstration first and use the remaining time to determine how far we can take the federated learning extension.

## Task 3: Evaluation and Expected Results

To demonstrate on-device learning, we will evaluate the classifier on a set of held-out recordings. We will report overall accuracy and a confusion matrix for the four initial classes, or for the revised class set if the pilot leads to a change. We will also report how often the classifier detects a window event during background recordings.

To assess feasibility on the Arduino, we will measure the time required for a training update, the time required to classify a new sensor segment, and the memory used during training. The main deliverable will be a working demonstration in which the Arduino learns from labeled examples and then recognizes events in a separate recording session. If we complete the federated learning extension, we will compare its results with those of independently trained boards using held-out recordings from each participating window.

### Technical questions

- Confusion between events. A firm close and a single knock may produce similar impacts. We will include both in the pilot, vary the force during data collection, and use the confusion matrix to identify persistent errors.
