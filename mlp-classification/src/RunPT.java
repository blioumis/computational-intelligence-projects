import java.io.FileReader;
import java.io.FileWriter;
import java.util.Scanner;
import java.util.Locale;

public class RunPT {

    public static void main(String[] args) {

        String TRAIN_FILE = "EX1_TRAIN.txt";
        String TEST_FILE = "EX1_TEST.txt";

        // Fixed input and output dimensions; the hidden sizes are user-defined.
        int d = 2;
        int K = 4;
        String act1 = "tanh";
        String act2 = "tanh";

        double learningRate = 0.001;
        double stoppingThreshold = 0.01;
        int minEpochs = 800;
        int maxEpochs = 5000;

        Scanner in = new Scanner(System.in);

        try {

            DataSet train = loadSet(TRAIN_FILE, K);
            DataSet test = loadSet(TEST_FILE, K);

            int N = train.getN();
            int H1, H2, H3;

            while (true) {
                System.out.print("H1 size: ");
                if (!in.hasNextInt()) {
                    System.out.print("Invalid H1 size. Enter a positive integer.\n");
                    in.next();
                    continue;
                }
                H1 = in.nextInt();
                if (H1 <= 0) {
                    System.out.print("Invalid H1 size. Enter a positive integer.\n");
                } else {
                    break;
                }
            }

            while (true) {
                System.out.print("H2 size: ");
                if (!in.hasNextInt()) {
                    System.out.print("Invalid H2 size. Enter a positive integer.\n");
                    in.next();
                    continue;
                }
                H2 = in.nextInt();
                if (H2 <= 0) {
                    System.out.print("Invalid H2 size. Enter a positive integer.\n");
                } else {
                    break;
                }
            }

            while (true) {
                System.out.print("H3 size: ");
                if (!in.hasNextInt()) {
                    System.out.print("Invalid H3 size. Enter a positive integer.\n");
                    in.next();
                    continue;
                }
                H3 = in.nextInt();
                if (H3 <= 0) {
                    System.out.print("Invalid H3 size. Enter a positive integer.\n");
                } else {
                    break;
                }
            }

            String act3;
            while (true) {
                System.out.println("Select activation function for 3rd layer");
                System.out.println("1: tanh, 2: logistic, 3: relu");
                System.out.print("Choose a number (1-3): ");

                if (!in.hasNextInt()) {
                    System.out.print("Invalid choice. Enter 1, 2 or 3.\n");
                    in.next();
                    continue;
                }
                int choice = in.nextInt();
                if (choice == 1) {
                    act3 = "tanh";
                    break;
                } else if (choice == 2) {
                    act3 = "logistic";
                    break;
                } else if (choice == 3) {
                    act3 = "relu";
                    break;
                } else {
                    System.out.print("Invalid choice. Enter 1, 2 or 3.\n");
                }
            }

            int batchSize;
            while (true) {
                System.out.print("Give the size of a mini-batch (a divisor of 4000): ");

                if (!in.hasNextInt()) {
                    System.out.print("Invalid batch size. Enter a positive divisor of 4000.\n");
                    in.next();
                    continue;
                }
                batchSize = in.nextInt();
                if (batchSize < 1 || batchSize > N || N % batchSize != 0) {
                    System.out.print("Invalid batch size. Enter a positive divisor of 4000.\n");
                } else {
                    System.out.println();
                    break;
                }
            }

            MLP net = new MLP(d, K, H1, H2, H3, act1, act2, act3, learningRate, batchSize, stoppingThreshold, minEpochs, maxEpochs);

            net.train(train.getX(), train.getT(), train.getN());

            double accuracy = net.evaluateAccuracy(test.getX(), test.getY(), test.getN());
            System.out.println("Test Accuracy(%): " + accuracy);

            String resultsFile = "RESULTS.txt";
            writeResults(resultsFile, test, net);
            System.out.println("Completed: " + resultsFile);

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        } finally {
            in.close();
        }
    }

    private static DataSet loadSet(String filename, int K) throws Exception {
        int N = countValidLines(filename);

        double[][] X = new double[N][2];
        int[] y = new int[N];
        double[][] T = new double[N][K];

        try (Scanner in = new Scanner(new FileReader(filename))) {
            in.useLocale(Locale.US);

            int i = 0;

            while (i < N && in.hasNext()) {
                double x1 = in.nextDouble();
                double x2 = in.nextDouble();
                int cat = in.nextInt();

                if (cat < 1 || cat > K) {
                    throw new IllegalArgumentException("Invalid class label: " + cat);
                }

                X[i][0] = x1;
                X[i][1] = x2;
                y[i] = cat;

                // Encode the class label as a one-hot target.
                T[i][cat - 1] = 1.0;

                i++;
            }
        }

        return new DataSet(X, T, y, N);
    }

    private static int countValidLines(String filename) throws Exception {
        Scanner in = new Scanner(new FileReader(filename)).useLocale(Locale.US);
        int count = 0;

        while (in.hasNextDouble()) {
            in.nextDouble();
            if (!in.hasNextDouble()) {
                break;
            }
            in.nextDouble();
            if (!in.hasNextInt()) {
                break;
            }
            in.nextInt();
            count++;
        }
        in.close();

        if (count != 4000) {
            throw new Exception("Not 4000 examples");
        }

        return count;
    }

    private static void writeResults(String outFile, DataSet test, MLP net) throws Exception {
        FileWriter fw = new FileWriter(outFile);

        for (int i = 0; i < test.getN(); i++) {
            int pred = net.predict(test.getX()[i]);
            int truth = test.getY()[i];
            String mark;
            if (pred == truth) {
                mark = "+";
            } else {
                mark = "-";
            }
            String line = test.getX()[i][0] + " " + test.getX()[i][1] + " " + truth + " " + mark + "\n";
            fw.write(line);
        }
        fw.close();
    }
}
