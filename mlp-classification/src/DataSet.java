public class DataSet {
    // Input vectors, one-hot targets, class labels and sample count.
    private double[][] X;
    private double[][] T;
    private int[] y;
    private int N;

    public DataSet(double[][] X, double[][] T, int[] y, int N) {
        this.X = X;
        this.T = T;
        this.y = y;
        this.N = N;
    }

    public double[][] getX() {
        return X;
    }
    public double[][] getT() {
        return T;
    }
    public int[] getY() {
        return y;
    }
    public int getN() {
        return N;
    }
}
