import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to prevent macOS crash
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

cm = np.array([[3429, 71],
               [118, 5828]])

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Fire", "Fire"])
disp.plot(cmap="Greens")

plt.title("Drone CNN Confusion Matrix")
plt.savefig("models/confusion_matrix.png", dpi=300)
print("Successfully generated the confusion matrix photo at models/confusion_matrix.png!")
