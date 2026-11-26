import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Locale;
import java.util.ArrayList;
import java.util.Random;
import java.util.Scanner;
public class KMeansAlgorithm {
    private static final String DATA_FILE = "CustomClusterData_9groups.txt";
    private static final int RUNS = 50;
    private static final int MAX_ITERATIONS = 100;
    private static final int[] M = {3, 5, 7, 9, 11, 13};

    public static void main(String[] args) {
        try {
            Point[] data = loadData(DATA_FILE);
            if (data.length == 0) {
                throw new IllegalArgumentException("The dataset is empty.");
            }
            try (FileWriter results = new FileWriter("results.txt")) {
                // Fixed seed for reproducible experiments.
                Random rand = new Random(12345L);

                for (int i = 0; i < M.length; i++) {
                    int m = M[i];

                    runKMeans(data, m, RUNS, MAX_ITERATIONS, rand, results);
                    System.out.println();
                }
            }
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }
    }

    private static Point[] loadData(String filename) throws Exception {
        ArrayList<Point> dataList = new ArrayList<Point>();
        Scanner in = new Scanner(new FileReader(filename)).useLocale(Locale.US);

        while (in.hasNextDouble()) {
            double x1 = in.nextDouble();
            if (!in.hasNextDouble()) {
                break;
            }
            double x2 = in.nextDouble();

            Point p = new Point(x1, x2);
            dataList.add(p);
        }
        in.close();

        Point[] data = new Point[dataList.size()];
        for (int i = 0; i < dataList.size(); i++) {
            data[i] = dataList.get(i);
        }

        return data;
    }

    private static void runKMeans(Point[] data, int m, int numRuns, int maxIterations, Random rand, FileWriter results) throws IOException {
        int dataSize = data.length;

        Point[] bestCenters = new Point[m];
        double bestError = Double.MAX_VALUE;

        System.out.println("Testing M=" + m + " clusters:");

        // Repeat with different initial centers and retain the lowest-error run.
        for (int i = 0; i < numRuns; i++) {
            Point[] centers = new Point[m];
            int[] clusters = new int[dataSize];

            initializeCenters(centers, data, dataSize, rand);

            for (int j = 0; j < maxIterations; j++) {
                assignClusters(data, clusters, centers, dataSize);
                updateCenters(centers, data, clusters, dataSize);
            }

            double error = calculateError(data, centers, clusters, dataSize);
            System.out.println("Run " + (i + 1) + ": Error = " + error);

            if (error < bestError) {
                bestError = error;

                for (int k = 0; k < m; k++) {
                    if (centers[k] != null) {
                        bestCenters[k] = new Point(centers[k]);
                    } else {
                        bestCenters[k] = null;
                    }
                }
            }
        }

        System.out.println("Best result for M=" + m + ": Error= " + bestError);
        results.write("M=" + m + " Error= " + bestError + "\n");
        for (int c = 0; c < m; c++) {
            if (bestCenters[c] != null) {
                System.out.println("Center " + c + ": (" + bestCenters[c].getX() + ", " + bestCenters[c].getY() + ")");
                results.write(bestCenters[c].getX() + " " + bestCenters[c].getY() + "\n");
            }
        }
        results.write("\n");
    }

    // K-means++ initialization: sample with probability proportional to squared distance.
    private static void initializeCenters(Point[] centers, Point[] data, int dataSize, Random rand) {
        int C = centers.length;
        double[] dists = new double[dataSize];

        // Choose the first center uniformly from the dataset.
        int first = rand.nextInt(dataSize);
        centers[0] = new Point(data[first]);

        for (int i = 1; i < C; i++) {
            double totalD = 0.0;

            for (int j = 0; j < dataSize; j++) {
                double minDist = Double.MAX_VALUE;

                for (int k = 0; k < i; k++) {
                    double dist = calculateDistance(data[j], centers[k]);
                    if (dist < minDist) {
                        minDist = dist;
                    }
                }

                double distSq = minDist * minDist;
                dists[j] = distSq;

                totalD = totalD + distSq;
            }

            // Sample the next center using cumulative squared-distance weights.
            double r = rand.nextDouble() * totalD;
            double cumulative = 0.0;
            int chosenIndex = 0;

            for (int j = 0; j < dataSize; j++) {
                cumulative = cumulative + dists[j];
                if (cumulative >= r) {
                    chosenIndex = j;
                    break;
                }
            }

            centers[i] = new Point(data[chosenIndex]);
        }
    }

    // Assign each point to its nearest center.
    public static void assignClusters(Point[] data, int[] clusters, Point[] centers, int dataSize) {
        int C = centers.length;

        for (int i = 0; i < dataSize; i++) {
            double bestDist = Double.MAX_VALUE;
            int bestCluster = 0;

            for (int k = 0; k < C; k++) {
                double dist = calculateDistance(data[i], centers[k]);
                if (dist < bestDist) {
                    bestDist = dist;
                    bestCluster = k;
                }
            }

            clusters[i] = bestCluster;
        }
    }

    // Replace each nonempty cluster center with its coordinate mean.
    public static void updateCenters(Point[] centers, Point[] data, int[] clusters, int dataSize) {

        int C = centers.length;
        double[] sumX = new double[C];
        double[] sumY = new double[C];
        int[] count = new int[C];

        for (int i = 0; i < dataSize; i++) {
            int c = clusters[i];
            sumX[c] = sumX[c] + data[i].getX();
            sumY[c] = sumY[c] + data[i].getY();
            count[c] = count[c] + 1;
        }

        for (int k = 0; k < C; k++) {
            if (count[k] > 0) {
                double newX = sumX[k] / count[k];
                double newY = sumY[k] / count[k];

                if (centers[k] == null) {
                    centers[k] = new Point(newX, newY);
                } else {
                    centers[k].setX(newX);
                    centers[k].setY(newY);
                }
            }
        }
    }

    private static double calculateDistance(Point a, Point b) {
        double dx = a.getX() - b.getX();
        double dy = a.getY() - b.getY();
        return Math.sqrt(dx * dx + dy * dy);
    }

    // Sum of squared distances to the assigned centers (SSE).
    private static double calculateError(Point[] data, Point[] centers, int[] clusters, int dataSize) {
        double error = 0.0;

        for (int i = 0; i < dataSize; i++) {
            Point p = data[i];
            Point c = centers[clusters[i]];

            double dx = p.getX() - c.getX();
            double dy = p.getY() - c.getY();

            error = error + dx * dx + dy * dy;
        }

        return error;
    }
}
