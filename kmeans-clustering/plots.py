from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "CustomClusterData_9groups.txt"
RESULTS_FILE = BASE_DIR / "results.txt"


def load_data(filename):
    xs = []
    ys = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            x, y = map(float, parts)
            xs.append(x)
            ys.append(y)
    return xs, ys


def load_results(filename):
    results = []
    current_m = None
    current_error = None
    current_centers = []

    with open(filename, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()

            if line == "":
                if current_m is not None:
                    results.append((current_m,current_error,current_centers))
                    current_m = None
                    current_error = None
                    current_centers = []
                continue

            if line.startswith("M="):
                parts = line.replace("=", " ").replace("Error", "Error ").split()
                current_m = int(parts[1])
                current_error = float(parts[3])
            else:
                x_str, y_str = line.split()
                x = float(x_str)
                y = float(y_str)
                current_centers.append((x, y))

    # Preserve the last block even without a trailing blank line.
    if current_m is not None:
        results.append((current_m,current_error,current_centers))

    return results


def main():
    data_x, data_y = load_data(DATA_FILE)

    results = load_results(RESULTS_FILE)

    m_values = []
    errors = []

    for m, error, centers in results:
        m_values.append(m)
        errors.append(error)

        cx = [c[0] for c in centers]
        cy= [c[1] for c in centers]

        plt.figure()

        plt.scatter(data_x, data_y, marker="+", s=95)

        plt.scatter(cx, cy,marker="*", s=120)

        plt.title(f"k-means best result (M={m}: Error= {error:.3f})")
        plt.xlabel("x1")
        plt.ylabel("x2")

    plt.figure()
    plt.plot(m_values, errors, "r-o")
    plt.title("Clustering Error vs. Number of Clusters")
    plt.xlabel("Number of Clusters (M)")
    plt.ylabel("Clustering Error")
    plt.grid(True)
    plt.xticks(m_values)

    plt.show()

if __name__ == "__main__":
    main()
