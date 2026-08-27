import numpy as np
import struct
import matplotlib.pyplot as plt


# ============================================================
# LOAD MNIST IMAGES
# ============================================================

def load_images(filename):
    with open(filename, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))

        return np.frombuffer(
            f.read(),
            dtype=np.uint8
        ).reshape(n, rows, cols)


# ============================================================
# LOAD MNIST LABELS
# ============================================================

def load_labels(filename):
    with open(filename, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))

        return np.frombuffer(
            f.read(),
            dtype=np.uint8
        )


# ============================================================
# LOAD DATA
# ============================================================

train_images = load_images(
    "data/train-images.idx3-ubyte"
)

train_labels = load_labels(
    "data/train-labels.idx1-ubyte"
)

test_images = load_images(
    "data/t10k-images.idx3-ubyte"
)

test_labels = load_labels(
    "data/t10k-labels.idx1-ubyte"
)


print("Images:", train_images.shape)
print("Labels:", train_labels.shape)
print("Test images:", test_images.shape)
print("Test labels:", test_labels.shape)


# ============================================================
# NETWORK ARCHITECTURE
# ============================================================

# Input       : 784
# Hidden 1    : 128
# Hidden 2    : 64
# Output      : 10


# ============================================================
# INITIALIZE NETWORK
# ============================================================

np.random.seed(42)


# 784 -> 128
weights_1 = (
    np.random.randn(784, 128)
    * np.sqrt(2 / 784)
)

biases_1 = np.zeros(128)


# 128 -> 64
weights_2 = (
    np.random.randn(128, 64)
    * np.sqrt(2 / 128)
)

biases_2 = np.zeros(64)


# 64 -> 10
weights_3 = (
    np.random.randn(64, 10)
    * np.sqrt(2 / 64)
)

biases_3 = np.zeros(10)


# ============================================================
# TRAINING SETTINGS
# ============================================================

learning_rate = 0.01
epochs = 5
batch_size = 32

num_train = len(train_images)
num_test = len(test_images)


# ============================================================
# LIVE TRAINING GRAPH
# ============================================================

plt.ion()

training_fig = plt.figure(
    figsize=(16, 9)
)

grid = training_fig.add_gridspec(
    2,
    4,
    height_ratios=[3, 2]
)


# ============================================================
# INPUT IMAGE
# ============================================================

ax_input = training_fig.add_subplot(
    grid[0, 0]
)

ax_input.set_title(
    "INPUT IMAGE"
)


# ============================================================
# HIDDEN LAYER 1
# ============================================================

ax_layer1 = training_fig.add_subplot(
    grid[0, 1]
)

ax_layer1.set_title(
    "HIDDEN LAYER 1\n128 NEURONS"
)


# ============================================================
# HIDDEN LAYER 2
# ============================================================

ax_layer2 = training_fig.add_subplot(
    grid[0, 2]
)

ax_layer2.set_title(
    "HIDDEN LAYER 2\n64 NEURONS"
)


# ============================================================
# OUTPUT
# ============================================================

ax_output = training_fig.add_subplot(
    grid[0, 3]
)

ax_output.set_title(
    "OUTPUT\n10 CLASSES"
)


# ============================================================
# LOSS GRAPH
# ============================================================

ax_loss = training_fig.add_subplot(
    grid[1, 0:2]
)

ax_loss.set_title(
    "LOSS PER EPOCH"
)

ax_loss.set_xlabel(
    "Epoch"
)

ax_loss.set_ylabel(
    "Loss"
)


# ============================================================
# ACCURACY GRAPH
# ============================================================

ax_accuracy = training_fig.add_subplot(
    grid[1, 2:4]
)

ax_accuracy.set_title(
    "TRAINING ACCURACY"
)

ax_accuracy.set_xlabel(
    "Epoch"
)

ax_accuracy.set_ylabel(
    "Accuracy (%)"
)

ax_accuracy.set_ylim(
    0,
    100
)


training_fig.tight_layout()

training_fig.show()


# ============================================================
# TRAINING HISTORY
# ============================================================

loss_history = []
accuracy_history = []


# ============================================================
# TRAINING
# ============================================================

for epoch in range(epochs):

    # --------------------------------------------------------
    # SHUFFLE DATA
    # --------------------------------------------------------

    indices = np.random.permutation(
        num_train
    )

    images = train_images[indices]
    labels = train_labels[indices]

    total_loss = 0
    correct = 0


    print("\n================================")
    print("EPOCH", epoch + 1)
    print("================================")


    # ========================================================
    # BATCH TRAINING
    # ========================================================

    for start in range(
        0,
        num_train,
        batch_size
    ):

        # ----------------------------------------------------
        # PREPARE BATCH
        # ----------------------------------------------------

        X = (
            images[
                start:start + batch_size
            ]
            .reshape(-1, 784)
            / 255.0
        )

        y = labels[
            start:start + batch_size
        ]

        m = len(X)


        # ====================================================
        # FORWARD PASS
        # ====================================================

        # ----------------------------------------------------
        # HIDDEN LAYER 1
        # ----------------------------------------------------

        z1 = (
            X @ weights_1
            + biases_1
        )

        a1 = np.maximum(
            0,
            z1
        )


        # ----------------------------------------------------
        # HIDDEN LAYER 2
        # ----------------------------------------------------

        z2 = (
            a1 @ weights_2
            + biases_2
        )

        a2 = np.maximum(
            0,
            z2
        )


        # ----------------------------------------------------
        # OUTPUT LAYER
        # ----------------------------------------------------

        z3 = (
            a2 @ weights_3
            + biases_3
        )


        # ====================================================
        # SOFTMAX
        # ====================================================

        exp_values = np.exp(
            z3
            - np.max(
                z3,
                axis=1,
                keepdims=True
            )
        )

        probabilities = (
            exp_values
            /
            np.sum(
                exp_values,
                axis=1,
                keepdims=True
            )
        )


        # ====================================================
        # PREDICTION
        # ====================================================

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        correct += np.sum(
            predictions == y
        )


        # ====================================================
        # LOSS
        # ====================================================

        correct_probabilities = (
            probabilities[
                np.arange(m),
                y
            ]
        )

        loss = -np.mean(
            np.log(
                correct_probabilities
                + 1e-15
            )
        )

        total_loss += loss * m


        # ====================================================
        # BACKPROPAGATION
        # ====================================================

        target = np.zeros_like(
            probabilities
        )

        target[
            np.arange(m),
            y
        ] = 1


        # ----------------------------------------------------
        # OUTPUT LAYER
        # ----------------------------------------------------

        dz3 = (
            probabilities
            - target
        )

        dW3 = (
            a2.T @ dz3
            / m
        )

        db3 = np.mean(
            dz3,
            axis=0
        )


        # ----------------------------------------------------
        # HIDDEN LAYER 2
        # ----------------------------------------------------

        da2 = (
            dz3
            @ weights_3.T
        )

        dz2 = (
            da2
            * (z2 > 0)
        )

        dW2 = (
            a1.T @ dz2
            / m
        )

        db2 = np.mean(
            dz2,
            axis=0
        )


        # ----------------------------------------------------
        # HIDDEN LAYER 1
        # ----------------------------------------------------

        da1 = (
            dz2
            @ weights_2.T
        )

        dz1 = (
            da1
            * (z1 > 0)
        )

        dW1 = (
            X.T @ dz1
            / m
        )

        db1 = np.mean(
            dz1,
            axis=0
        )


        # ====================================================
        # UPDATE WEIGHTS
        # ====================================================

        weights_3 -= (
            learning_rate * dW3
        )

        biases_3 -= (
            learning_rate * db3
        )


        weights_2 -= (
            learning_rate * dW2
        )

        biases_2 -= (
            learning_rate * db2
        )


        weights_1 -= (
            learning_rate * dW1
        )

        biases_1 -= (
            learning_rate * db1
        )


        # ====================================================
        # LIVE VISUALIZATION
        # ====================================================

        if (
            start % (batch_size * 100) == 0
            or start + batch_size >= num_train
        ):

            # ------------------------------------------------
            # INPUT
            # ------------------------------------------------

            ax_input.clear()

            ax_input.imshow(
                X[0].reshape(28, 28),
                cmap="gray"
            )

            ax_input.set_title(
                f"INPUT IMAGE\nActual: {y[0]}"
            )

            ax_input.axis("off")


            # ------------------------------------------------
            # HIDDEN LAYER 1
            # ------------------------------------------------

            ax_layer1.clear()

            layer1_visual = (
                a1[0].reshape(16, 8)
            )

            ax_layer1.imshow(
                layer1_visual,
                cmap="viridis"
            )

            ax_layer1.set_title(
                "HIDDEN LAYER 1\n128 NEURONS"
            )

            ax_layer1.set_xticks([])
            ax_layer1.set_yticks([])


            # ------------------------------------------------
            # HIDDEN LAYER 2
            # ------------------------------------------------

            ax_layer2.clear()

            layer2_visual = (
                a2[0].reshape(8, 8)
            )

            ax_layer2.imshow(
                layer2_visual,
                cmap="viridis"
            )

            ax_layer2.set_title(
                "HIDDEN LAYER 2\n64 NEURONS"
            )

            ax_layer2.set_xticks([])
            ax_layer2.set_yticks([])


            # ------------------------------------------------
            # OUTPUT
            # ------------------------------------------------

            ax_output.clear()

            ax_output.bar(
                range(10),
                probabilities[0]
            )

            ax_output.set_xticks(
                range(10)
            )

            ax_output.set_xlabel(
                "Digit"
            )

            ax_output.set_ylabel(
                "Probability"
            )

            current_prediction = np.argmax(
                probabilities[0]
            )

            ax_output.set_title(
                f"OUTPUT\n"
                f"Prediction: {current_prediction}"
            )

            ax_output.set_ylim(
                0,
                1
            )


            # ------------------------------------------------
            # CURRENT LOSS
            # ------------------------------------------------

            current_loss = (
                total_loss
                /
                (start + m)
            )


            # ------------------------------------------------
            # CURRENT ACCURACY
            # ------------------------------------------------

            current_accuracy = (
                correct
                /
                (start + m)
                *
                100
            )


            # ------------------------------------------------
            # TITLE
            # ------------------------------------------------

            training_fig.suptitle(
                f"NEURAL NETWORK LIVE TRAINING | "
                f"EPOCH {epoch + 1}/{epochs} | "
                f"BATCH {start // batch_size + 1}/"
                f"{int(np.ceil(num_train / batch_size))}\n"
                f"Loss: {current_loss:.4f} | "
                f"Accuracy: {current_accuracy:.2f}%",
                fontsize=15
            )


            training_fig.tight_layout()

            training_fig.canvas.draw()

            training_fig.canvas.flush_events()

            plt.pause(0.001)


    # ========================================================
    # END OF EPOCH
    # ========================================================

    average_loss = (
        total_loss
        /
        num_train
    )

    accuracy = (
        correct
        /
        num_train
    )


    loss_history.append(
        average_loss
    )

    accuracy_history.append(
        accuracy * 100
    )


    print(
        "Average loss:",
        average_loss
    )

    print(
        "Training accuracy:",
        accuracy * 100,
        "%"
    )


    # ========================================================
    # UPDATE LOSS GRAPH
    # ========================================================

    ax_loss.clear()

    ax_loss.plot(
        range(
            1,
            len(loss_history) + 1
        ),
        loss_history,
        marker="o"
    )

    ax_loss.set_title(
        "LOSS PER EPOCH"
    )

    ax_loss.set_xlabel(
        "Epoch"
    )

    ax_loss.set_ylabel(
        "Loss"
    )

    ax_loss.set_xticks(
        range(
            1,
            len(loss_history) + 1
        )
    )


    # ========================================================
    # UPDATE ACCURACY GRAPH
    # ========================================================

    ax_accuracy.clear()

    ax_accuracy.plot(
        range(
            1,
            len(accuracy_history) + 1
        ),
        accuracy_history,
        marker="o"
    )

    ax_accuracy.set_title(
        "TRAINING ACCURACY PER EPOCH"
    )

    ax_accuracy.set_xlabel(
        "Epoch"
    )

    ax_accuracy.set_ylabel(
        "Accuracy (%)"
    )

    ax_accuracy.set_ylim(
        0,
        100
    )

    ax_accuracy.set_xticks(
        range(
            1,
            len(accuracy_history) + 1
        )
    )


    training_fig.tight_layout()

    training_fig.canvas.draw()

    training_fig.canvas.flush_events()

    plt.pause(0.1)


# ============================================================
# TESTING
# ============================================================

print("\n================================")
print("TESTING")
print("================================")


test_predictions = []

test_correct = 0


for i in range(num_test):

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    x = (
        test_images[i]
        .reshape(784)
        / 255.0
    )

    label = test_labels[i]


    # ========================================================
    # FORWARD PASS
    # ========================================================

    z1 = (
        x @ weights_1
        + biases_1
    )

    a1 = np.maximum(
        0,
        z1
    )


    z2 = (
        a1 @ weights_2
        + biases_2
    )

    a2 = np.maximum(
        0,
        z2
    )


    z3 = (
        a2 @ weights_3
        + biases_3
    )


    # ========================================================
    # SOFTMAX
    # ========================================================

    exp_values = np.exp(
        z3 - np.max(z3)
    )

    probabilities = (
        exp_values
        /
        np.sum(exp_values)
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = np.argmax(
        probabilities
    )

    test_predictions.append(
        prediction
    )


    if prediction == label:
        test_correct += 1


# ============================================================
# TEST PREDICTIONS ARRAY
# ============================================================

test_predictions = np.array(
    test_predictions
)


# ============================================================
# TEST ACCURACY
# ============================================================

test_accuracy = (
    test_correct
    /
    num_test
)


print("\n================================")
print("TESTING COMPLETE")
print("================================")

print(
    "Test images:",
    num_test
)

print(
    "Correct:",
    test_correct
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# PRECISION / RECALL / F1
# ============================================================

print("\n================================")
print("PRECISION / RECALL / F1-SCORE")
print("================================")


precisions = []
recalls = []
f1_scores = []


for digit in range(10):

    # --------------------------------------------------------
    # TRUE POSITIVE
    # --------------------------------------------------------

    TP = np.sum(
        (test_predictions == digit)
        &
        (test_labels == digit)
    )


    # --------------------------------------------------------
    # FALSE POSITIVE
    # --------------------------------------------------------

    FP = np.sum(
        (test_predictions == digit)
        &
        (test_labels != digit)
    )


    # --------------------------------------------------------
    # FALSE NEGATIVE
    # --------------------------------------------------------

    FN = np.sum(
        (test_predictions != digit)
        &
        (test_labels == digit)
    )


    # --------------------------------------------------------
    # PRECISION
    # --------------------------------------------------------

    if TP + FP == 0:
        precision = 0
    else:
        precision = (
            TP
            /
            (TP + FP)
        )


    # --------------------------------------------------------
    # RECALL
    # --------------------------------------------------------

    if TP + FN == 0:
        recall = 0
    else:
        recall = (
            TP
            /
            (TP + FN)
        )


    # --------------------------------------------------------
    # F1 SCORE
    # --------------------------------------------------------

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = (
            2
            * precision
            * recall
            /
            (precision + recall)
        )


    precisions.append(
        precision
    )

    recalls.append(
        recall
    )

    f1_scores.append(
        f1
    )


    print(
        f"Digit {digit}: "
        f"Precision = {precision * 100:.2f}% | "
        f"Recall = {recall * 100:.2f}% | "
        f"F1 = {f1 * 100:.2f}%"
    )


# ============================================================
# OVERALL METRICS
# ============================================================

macro_precision = np.mean(
    precisions
)

macro_recall = np.mean(
    recalls
)

macro_f1 = np.mean(
    f1_scores
)


print("\n================================")
print("OVERALL METRICS")
print("================================")


print(
    f"Accuracy : "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Precision: "
    f"{macro_precision * 100:.2f}%"
)

print(
    f"Recall   : "
    f"{macro_recall * 100:.2f}%"
)

print(
    f"F1 Score : "
    f"{macro_f1 * 100:.2f}%"
)


# ============================================================
# SINGLE IMAGE - STEP BY STEP
# ============================================================

print("\n\n")

print(
    "============================================================"
)

print(
    "       SINGLE IMAGE - STEP BY STEP FORWARD PASS"
)

print(
    "============================================================"
)


# ============================================================
# SELECT ONE TEST IMAGE
# ============================================================

index = 51

image = test_images[index]

actual_label = test_labels[index]


# ============================================================
# STEP 1 - INPUT
# ============================================================

x = (
    image.reshape(784)
    / 255.0
)


print("\nSTEP 1 - INPUT")
print("----------------------------")

print(
    "Image index:",
    index
)

print(
    "Actual digit:",
    actual_label
)

print(
    "Image shape:",
    image.shape
)

print(
    "Pixel range:",
    image.min(),
    "to",
    image.max()
)


# ============================================================
# STEP 2 - HIDDEN LAYER 1
# ============================================================

z1 = (
    x @ weights_1
    + biases_1
)

a1 = np.maximum(
    0,
    z1
)


print("\nSTEP 2 - HIDDEN LAYER 1")
print("----------------------------")

print(
    "784 inputs -> 128 neurons"
)

print(
    "Activation shape:",
    a1.shape
)

print(
    "Active neurons:",
    np.sum(a1 > 0),
    "/ 128"
)


# ============================================================
# STEP 3 - HIDDEN LAYER 2
# ============================================================

z2 = (
    a1 @ weights_2
    + biases_2
)

a2 = np.maximum(
    0,
    z2
)


print("\nSTEP 3 - HIDDEN LAYER 2")
print("----------------------------")

print(
    "128 inputs -> 64 neurons"
)

print(
    "Activation shape:",
    a2.shape
)

print(
    "Active neurons:",
    np.sum(a2 > 0),
    "/ 64"
)


# ============================================================
# STEP 4 - OUTPUT
# ============================================================

z3 = (
    a2 @ weights_3
    + biases_3
)


print("\nSTEP 4 - OUTPUT LAYER")
print("----------------------------")

print(
    "64 inputs -> 10 neurons"
)

print(
    "Raw output:"
)

print(z3)


# ============================================================
# STEP 5 - SOFTMAX
# ============================================================

exp_values = np.exp(
    z3 - np.max(z3)
)

probabilities = (
    exp_values
    /
    np.sum(exp_values)
)


print("\nSTEP 5 - SOFTMAX")
print("----------------------------")


for digit in range(10):

    print(
        f"Digit {digit}: "
        f"{probabilities[digit] * 100:.4f}%"
    )


# ============================================================
# STEP 6 - FINAL PREDICTION
# ============================================================

prediction = np.argmax(
    probabilities
)

confidence = (
    probabilities[prediction]
    * 100
)


print(
    "\n============================================================"
)

print(
    "                    FINAL RESULT"
)

print(
    "============================================================"
)


print(
    "Actual digit    :",
    actual_label
)

print(
    "Predicted digit :",
    prediction
)

print(
    f"Confidence      : {confidence:.2f}%"
)


if prediction == actual_label:

    print(
        "Result          : CORRECT ✓"
    )

else:

    print(
        "Result          : WRONG ✗"
    )


# ============================================================
# SINGLE IMAGE VISUALIZATION
# ============================================================

# IMPORTANT:
# We DO NOT close the training figure.
# A NEW figure is created for the single image.

single_fig = plt.figure(
    figsize=(16, 9)
)

single_grid = single_fig.add_gridspec(
    2,
    4,
    height_ratios=[3, 2]
)


# ============================================================
# 1. ORIGINAL INPUT IMAGE
# ============================================================

ax1 = single_fig.add_subplot(
    single_grid[0, 0]
)

ax1.imshow(
    image,
    cmap="gray"
)

ax1.set_title(
    f"INPUT IMAGE\n"
    f"Actual: {actual_label}"
)

ax1.axis("off")


# ============================================================
# 2. HIDDEN LAYER 1
# ============================================================

ax2 = single_fig.add_subplot(
    single_grid[0, 1]
)

ax2.imshow(
    a1.reshape(16, 8),
    cmap="viridis"
)

ax2.set_title(
    "HIDDEN LAYER 1\n"
    "784 → 128 NEURONS"
)

ax2.set_xticks([])
ax2.set_yticks([])


# ============================================================
# 3. HIDDEN LAYER 2
# ============================================================

ax3 = single_fig.add_subplot(
    single_grid[0, 2]
)

ax3.imshow(
    a2.reshape(8, 8),
    cmap="viridis"
)

ax3.set_title(
    "HIDDEN LAYER 2\n"
    "128 → 64 NEURONS"
)

ax3.set_xticks([])
ax3.set_yticks([])


# ============================================================
# 4. OUTPUT PROBABILITIES
# ============================================================

ax4 = single_fig.add_subplot(
    single_grid[0, 3]
)

ax4.bar(
    range(10),
    probabilities
)

ax4.set_xticks(
    range(10)
)

ax4.set_ylim(
    0,
    1
)

ax4.set_xlabel(
    "Digit"
)

ax4.set_ylabel(
    "Probability"
)

ax4.set_title(
    f"OUTPUT\n"
    f"Prediction: {prediction}"
)


# ============================================================
# 5. NORMALIZED INPUT
# ============================================================

ax5 = single_fig.add_subplot(
    single_grid[1, 0]
)

ax5.imshow(
    x.reshape(28, 28),
    cmap="gray"
)

ax5.set_title(
    "NORMALIZED INPUT\n"
    "28 × 28 → 784"
)

ax5.axis("off")


# ============================================================
# 6. ACTIVE NEURONS
# ============================================================

ax6 = single_fig.add_subplot(
    single_grid[1, 1]
)

ax6.bar(
    ["Layer 1", "Layer 2"],
    [
        np.sum(a1 > 0),
        np.sum(a2 > 0)
    ]
)

ax6.set_title(
    "ACTIVE NEURONS"
)

ax6.set_ylabel(
    "Number of Active Neurons"
)


# ============================================================
# 7. RAW OUTPUT
# ============================================================

ax7 = single_fig.add_subplot(
    single_grid[1, 2]
)

ax7.bar(
    range(10),
    z3
)

ax7.set_xticks(
    range(10)
)

ax7.set_xlabel(
    "Digit"
)

ax7.set_ylabel(
    "Raw Score"
)

ax7.set_title(
    "OUTPUT BEFORE SOFTMAX"
)


# ============================================================
# 8. FINAL RESULT
# ============================================================

ax8 = single_fig.add_subplot(
    single_grid[1, 3]
)

ax8.axis("off")


ax8.text(
    0.5,
    0.75,
    f"ACTUAL\n{actual_label}",
    ha="center",
    va="center",
    fontsize=18
)


ax8.text(
    0.5,
    0.50,
    f"PREDICTED\n{prediction}",
    ha="center",
    va="center",
    fontsize=18
)


ax8.text(
    0.5,
    0.25,
    f"CONFIDENCE\n{confidence:.2f}%",
    ha="center",
    va="center",
    fontsize=16
)


# ============================================================
# FINAL TITLE
# ============================================================

single_fig.suptitle(
    "SINGLE TEST IMAGE - COMPLETE NEURAL NETWORK FORWARD PASS",
    fontsize=18
)

single_fig.tight_layout()


# ============================================================
# KEEP BOTH WINDOWS OPEN
# ============================================================

plt.ioff()

plt.show()