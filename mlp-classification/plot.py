from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

x1, x2, categories, results = [], [], [], []
with open(BASE_DIR / "RESULTS.txt", "r", encoding="utf-8") as f:
    for line in f:
        data = line.strip().split()
        if len(data) != 4:
            continue
        x1.append(float(data[0]))
        x2.append(float(data[1]))
        categories.append(int(data[2]))
        results.append(data[3])

plt.figure(figsize=(8, 8))

# Label each marker type only once.
correct_plotted = False
incorrect_plotted = False
for i in range(len(x1)):
    if results[i] == '+':
        plt.plot(x1[i], x2[i], 'b+', label='Correct' if not correct_plotted else "")
        correct_plotted = True
    else:
        plt.plot(x1[i], x2[i], 'rx', label='Incorrect' if not incorrect_plotted else "")
        incorrect_plotted = True

plt.title("Classification Results")
plt.xlabel("x1")
plt.ylabel("x2")

plt.legend(loc='upper center', bbox_to_anchor=(-0.1, 1.0), frameon=True)
plt.grid(True)
plt.show()
