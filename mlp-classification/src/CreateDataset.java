import java.io.FileWriter;
import java.util.Random;

public class CreateDataset {

    // Apply the geometric classification rules in the assignment.
    private static int classify(double x1, double x2) {

        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 > 0.5 && x2 > 0.5) {
            return 1;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 < 0.5 && x2 > 0.5) {
            return 2;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 > 0.5 && x2 < 0.5) {
            return 2;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 < 0.5 && x2 < 0.5) {
            return 1;
        }

        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 > 1.5 && x2 > 0.5) {
            return 1;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 < 1.5 && x2 > 0.5) {
            return 2;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 > 1.5 && x2 < 0.5) {
            return 2;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 0.5) * (x2 - 0.5)) < 0.2 && x1 < 1.5 && x2 < 0.5) {
            return 1;
        }

        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 > 0.5 && x2 > 1.5) {
            return 1;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 < 0.5 && x2 > 1.5) {
            return 2;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 > 0.5 && x2 < 1.5) {
            return 2;
        }
        if (((x1 - 0.5) * (x1 - 0.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 < 0.5 && x2 < 1.5) {
            return 1;
        }

        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 > 1.5 && x2 > 1.5) {
            return 1;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 < 1.5 && x2 > 1.5) {
            return 2;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 > 1.5 && x2 < 1.5) {
            return 2;
        }
        if (((x1 - 1.5) * (x1 - 1.5) + (x2 - 1.5) * (x2 - 1.5)) < 0.2 && x1 < 1.5 && x2 < 1.5) {
            return 1;
        }

        // Points outside the circular regions belong to class 3 or 4.
        double prod = (x1 - 1.0) * (x2 - 1.0);
        if (prod > 0.0) {
            return 3;
        } else {
            return 4;
        }
    }

    private static void generateSamples(FileWriter out, int n, Random rng) throws Exception {
        for (int i = 0; i < n; i++) {
            double x1 = 2.0 * rng.nextDouble();
            double x2 = 2.0 * rng.nextDouble();
            int c = classify(x1, x2);
            out.write(x1 + " " + x2 + " " + c + "\n");
        }
    }

    public static void main(String[] args) {
        String train = "EX1_TRAIN.txt";
        String test = "EX1_TEST.txt";
        int trainCount = 4000;
        int testCount = 4000;

        // Fixed seed keeps the generated datasets reproducible.
        Random rng = new Random(12345L);

        try (FileWriter trainOut = new FileWriter(train);
            FileWriter testOut = new FileWriter(test)) {

            generateSamples(trainOut, trainCount, rng);
            generateSamples(testOut, testCount, rng);

            System.out.println("Creation completed");
        }
        catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }
    }
}
