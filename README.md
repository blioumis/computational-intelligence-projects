# Computational Intelligence Projects

Two computational intelligence projects developed in Java as part of the Computational Intelligence course at the Department of Computer Science and Engineering, University of Ioannina.

The projects focus on supervised learning through a Multilayer Perceptron (MLP) and unsupervised learning through the K-Means clustering algorithm.

## Technologies

- Java
- Python
- Matplotlib
- Eclipse IDE
- Object-Oriented Programming
- Machine Learning
- Neural Networks
- Data Visualization

## Project 1 - Multilayer Perceptron (MLP)

A neural network implemented from scratch for the classification of two-dimensional data into four categories.

### Features

- Synthetic training and testing dataset generation
- Three configurable hidden layers
- Tanh activation function in the first two hidden layers
- Configurable activation function (Tanh, Logistic or ReLU) in the third hidden layer
- Logistic activation function in the output layer
- Backpropagation
- Mini-batch gradient descent
- Configurable batch size
- Input validation
- Classification accuracy evaluation
- Visualization of correct and incorrect classifications

### Neural Network Configuration

The following configuration was used to reproduce the best accuracy recorded in the original experiments.

| Parameter | Value |
|---|---|
| Input neurons | 2 |
| First hidden layer | 25 |
| Second hidden layer | 25 |
| Third hidden layer | 25 |
| Output neurons | 4 |
| First hidden layer activation | Tanh |
| Second hidden layer activation | Tanh |
| Third hidden layer activation | Logistic |
| Output layer activation | Logistic |
| Learning rate | 0.001 |
| Mini-batch size | 20 |
| Training samples | 4,000 |
| Testing samples | 4,000 |
| Maximum epochs | 5,000 |

### Classification Results

| Metric | Result |
|---|---:|
| Test accuracy | 96.40% |
| Correct classifications | 3,856 |
| Incorrect classifications | 144 |
| Total testing samples | 4,000 |

![MLP Classification Results](docs/plots/mlp-classification-results.png)

Blue markers represent correctly classified samples, while red markers represent incorrectly classified samples.

### Training and Evaluation

![MLP Training Results](docs/screenshots/mlp-training-results.png)

### Input Validation

![MLP Input Validation](docs/screenshots/mlp-input-validation.png)

## Project 2 - K-Means Clustering

An implementation of the K-Means clustering algorithm from scratch, using K-Means++ centroid initialization.

The algorithm evaluates different numbers of clusters on a synthetic two-dimensional dataset.

### Features

- Synthetic dataset generation
- K-Means++ centroid initialization
- Euclidean distance
- Iterative centroid updates
- Multiple independent executions
- Sum of Squared Errors (SSE) evaluation
- Selection of the best result for each cluster count
- Automatic export of results
- Cluster and centroid visualization

### Dataset

| Group | Number of points |
|---|---:|
| 5 larger groups | 750 |
| 4 smaller groups | 300 |
| Random noise | 150 |
| Total | 1,200 |

### Experimental Configuration

| Parameter | Value |
|---|---|
| Cluster counts | 3, 5, 7, 9, 11, 13 |
| Runs per configuration | 50 |
| Iterations per run | 100 |
| Total runs | 300 |

### Clustering Results

| Number of clusters | Best SSE |
|---:|---:|
| 3 | 346.6776 |
| 5 | 102.7687 |
| 7 | 75.5948 |
| 9 | 51.1850 |
| 11 | 43.2493 |
| 13 | 37.2181 |

### Clustering Visualization

| M = 3 | M = 5 |
|---|---|
| ![3 Clusters](docs/plots/kmeans-3-clusters.png) | ![5 Clusters](docs/plots/kmeans-5-clusters.png) |

| M = 7 | M = 9 |
|---|---|
| ![7 Clusters](docs/plots/kmeans-7-clusters.png) | ![9 Clusters](docs/plots/kmeans-9-clusters.png) |

| M = 11 | M = 13 |
|---|---|
| ![11 Clusters](docs/plots/kmeans-11-clusters.png) | ![13 Clusters](docs/plots/kmeans-13-clusters.png) |

### Clustering Error Comparison

![Clustering Error Comparison](docs/plots/kmeans-error-comparison.png)

The graph illustrates how the clustering error changes as the number of clusters increases. It is presented as an experimental comparison rather than a method for determining the optimal number of clusters.

## Repository Structure

```text
computational-intelligence-projects/
├── mlp-classification/
│   ├── src/
│   │   ├── CreateDataset.java
│   │   ├── DataSet.java
│   │   ├── MLP.java
│   │   └── RunPT.java
│   ├── EX1_TRAIN.txt
│   ├── EX1_TEST.txt
│   ├── RESULTS.txt
│   └── plot.py
├── kmeans-clustering/
│   ├── src/
│   │   ├── CreateClusterData.java
│   │   ├── KMeansAlgorithm.java
│   │   └── Point.java
│   ├── CustomClusterData_9groups.txt
│   ├── results.txt
│   └── plots.py
├── docs/
│   ├── screenshots/
│   └── plots/
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Java Development Kit (JDK 17 or later)
- Python 3
- Matplotlib

Install Matplotlib:

```bash
python -m pip install matplotlib
```

### Running the MLP Project

Navigate to the project directory:

```bash
cd mlp-classification
```

Compile the Java source files:

```bash
javac -d out src/CreateDataset.java src/DataSet.java src/MLP.java src/RunPT.java
```

Generate the datasets:

```bash
java -cp out CreateDataset
```

Run the neural network:

```bash
java -cp out RunPT
```

Enter the desired neural network parameters when prompted.

To reproduce the reported classification results, use the following configuration:

| Input | Value |
|---|---:|
| H1 size | 25 |
| H2 size | 25 |
| H3 size | 25 |
| Activation function | 2 (Logistic) |
| Mini-batch size | 20 |

Visualize the classification results:

```bash
python plot.py
```

### Running the K-Means Project

Navigate to the project directory from the repository root:

```bash
cd kmeans-clustering
```

Compile the Java source files:

```bash
javac -d out src/CreateClusterData.java src/KMeansAlgorithm.java src/Point.java
```

Generate the dataset:

```bash
java -cp out CreateClusterData
```

Run the clustering algorithm:

```bash
java -cp out KMeansAlgorithm
```

Visualize the clustering results:

```bash
python plots.py
```

## Testing and Verification

Both projects were manually tested after code cleanup.

- Successful dataset generation
- Validation of MLP input parameters
- Successful neural network training and evaluation
- Reproduction of the original 96.40% classification accuracy
- Successful completion of all 300 K-Means runs
- Reproduction of the original best SSE values
- Successful generation of output files
- Successful execution of visualization scripts

## Academic Context and Authorship

Both projects were developed individually by the repository author as part of the Computational Intelligence course.

After the original submission, AI-assisted code cleanup was performed to improve naming conventions, comments, input validation, resource management and result file handling.

The original core algorithms were preserved, and the original experimental results were reproduced after the cleanup.

## References

- [K-Means++ Initialization](https://en.wikipedia.org/wiki/K-means%2B%2B)

## Copyright and Attribution

The original MLP and K-Means implementations and their documentation
were developed individually by the repository author.

All rights reserved for the original student-developed code and
documentation. No open-source license is granted for these contributions.

The projects may not be presented as another person's own work or falsely
attributed to someone other than their author. Reuse or redistribution
requires the author's permission, except as otherwise permitted by
applicable law or the GitHub platform terms.

The original academic assignment specifications and any third-party
software remain subject to the rights of their respective owners.
