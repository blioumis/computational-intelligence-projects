import java.io.FileWriter;
import java.util.Random;
public class CreateClusterData {

    private static final String OUTPUT_FILE = "CustomClusterData_9groups.txt";

    public static void main(String[] args) {
        try {
            generateData(OUTPUT_FILE);
            System.out.println(OUTPUT_FILE + " created");
        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }
    }

    public static void generateData(String filename) throws Exception {
        FileWriter fw = new FileWriter(filename);
        // Fixed seed makes the dataset reproducible.
        Random rand = new Random(12345L);

        // Nine groups, followed by uniformly distributed noise.
        writePoints(fw, rand, 150, 0.75, 1.25, 0.75, 1.25);
        writePoints(fw, rand, 150, 0.0, 0.5, 0.0, 0.5);
        writePoints(fw, rand, 150, 0.0, 0.5, 1.5, 2.0);
        writePoints(fw, rand, 150, 1.5, 2.0, 0.0, 0.5);
        writePoints(fw, rand, 150, 1.5, 2.0, 1.5, 2.0);

        writePoints(fw, rand, 75, 0.6, 0.8, 0.0, 0.4);
        writePoints(fw, rand, 75, 0.6, 0.8, 1.6, 2.0);
        writePoints(fw, rand, 75, 1.2, 1.4, 0.0, 0.4);
        writePoints(fw, rand, 75, 1.2, 1.4, 1.6, 2.0);

        // Add 150 noise points across the full domain.
        writePoints(fw, rand, 150, 0.0, 2.0, 0.0, 2.0);

        fw.close();
    }

    private static void writePoints(FileWriter fw, Random rand, int n, double xMin, double xMax, double yMin, double yMax) throws Exception {

        for (int i = 0; i < n; i++) {
            double x = xMin + rand.nextDouble() * (xMax - xMin);
            double y = yMin + rand.nextDouble() * (yMax - yMin);
            fw.write(x + " " + y + "\n");
        }
    }
}
