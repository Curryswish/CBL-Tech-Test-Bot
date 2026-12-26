from main import intent_classifier
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


# 20 manually labeled test examples

test_data = [
    # chat
    ("Explain time-space compression.", "chat"),
    ("What event occurs on December 25th every year", "chat"),
    ("How many states are in the United States.", "chat"),
    ("Sally has 2026 apples. If Johnny took five of Sally's apples, how many apples does Sally have left?", "chat"),

    # ask_time
    ("What time is it right now?", "ask_time"),
    ("What is today's date?", "ask_time"),
    ("Currently what date is it and whats specifically the time", "ask_time"),
    ("On the calendar, what day is it today?", "ask_time"),

    # memory_write
    ("Remember that I enjoy basketball.", "memory_write"),
    ("Save that my favorite subject is math.", "memory_write"),
    ("Store that I play three instruments.", "memory_write"),
    ("Save in your memory that I'm interested in programming", "memory_write"),

    # memory_read
    ("What sport do I enjoy?", "memory_read"),
    ("What subject do I play?", "memory_read"),
    ("Do I play instruments, if so which ones", "memory_read"),
    ("What am I interested in?", "memory_read"),

    # camera_request
    ("Open my camera.", "camera_request"),
    ("Use my webcam.", "camera_request"),
    ("Take a picture with my camera.", "camera_request"),
    ("Access my camera", "camera_request")
]

correct = 0
predictions =[]
actual_labels = []

for prompt, actual_intent in test_data:
    predicted_intent = intent_classifier(prompt)
    predictions.append(predicted_intent)
    actual_labels.append(actual_intent)

    if predicted_intent == actual_intent:
        correct += 1

    print("Prompt:", prompt)
    print("Actual:", actual_intent)
    print("Predicted:", predicted_intent)
    print()

accuracy = (correct / len(test_data)) * 100

print("Correct predictions:", correct, "/", len(test_data))
print("Accuracy:", accuracy, "%")


labels = ["chat", "ask_time", "memory_write", "memory_read", "camera_request"]

matrix = confusion_matrix(
    actual_labels,
    predictions,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
)

display.plot(xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()