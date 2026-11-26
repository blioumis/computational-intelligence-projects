import java.util.Random;

public class MLP {

    private int d;
    private int K;
    private int H1, H2, H3;

    private double learningRate;
    private int batchSize;
    private double stoppingThreshold;
    private int minEpochs;
    private int maxEpochs;

    private String act1;
    private String act2;
    private String act3;

    // Weight matrices connect consecutive layers.
    private double[][] W1;
    private double[][] W2;
    private double[][] W3;
    private double[][] W4;

    // Bias vectors for the hidden and output layers.
    private double[] w0Hidden1;
    private double[] w0Hidden2;
    private double[] w0Hidden3;
    private double[] w0Out;

    // Activations cached for backpropagation.
    private double[] hiddenOutput1, hiddenOutput2, hiddenOutput3;
    private double[] output;

    // Error signals (deltas) for each layer.
    private double[] outputError, hidden3Error, hidden2Error, hidden1Error;

    // Accumulate weight and bias gradients across a mini-batch.
    private double[][] gradWInputHidden1, gradWHidden1Hidden2, gradWHidden2Hidden3, gradWHidden3Output;
    private double[] gradBHidden1, gradBHidden2, gradBHidden3, gradBOutput;

    private Random rng;

    public MLP(int d, int K, int H1, int H2, int H3, String act1, String act2, String act3, double learningRate, int batchSize, double stoppingThreshold, int minEpochs, int maxEpochs) {
        this.d = d;
        this.K = K;
        this.H1 = H1;
        this.H2 = H2;
        this.H3 = H3;
        this.act1 = act1;
        this.act2 = act2;
        this.act3 = act3;
        this.learningRate = learningRate;
        this.batchSize = batchSize;
        this.stoppingThreshold = stoppingThreshold;
        this.minEpochs = minEpochs;
        this.maxEpochs = maxEpochs;
        // Fixed seed for reproducible initialization.
        this.rng = new Random(12345L);

        W1 = new double[d][H1];
        W2 = new double[H1][H2];
        W3 = new double[H2][H3];
        W4 = new double[H3][K];
        w0Hidden1 = new double[H1];
        w0Hidden2 = new double[H2];
        w0Hidden3 = new double[H3];
        w0Out = new double[K];
        hiddenOutput1 = new double[H1];
        hiddenOutput2 = new double[H2];
        hiddenOutput3 = new double[H3];
        output = new double[K];
        hidden1Error = new double[H1];
        hidden2Error = new double[H2];
        hidden3Error = new double[H3];
        outputError = new double[K];
        gradWInputHidden1 = new double[d][H1];
        gradWHidden1Hidden2 = new double[H1][H2];
        gradWHidden2Hidden3 = new double[H2][H3];
        gradWHidden3Output = new double[H3][K];
        gradBHidden1 = new double[H1];
        gradBHidden2 = new double[H2];
        gradBHidden3 = new double[H3];
        gradBOutput = new double[K];

        initWeights(-1.0, 1.0);
    }

    private void initWeights(double low, double high) {
        double range = high - low;

        for (int i = 0; i < d; i++) {
            for (int j = 0; j < H1; j++) {
                W1[i][j] = low + range * rng.nextDouble();
            }
        }

        for (int i = 0; i < H1; i++) {
            for (int j = 0; j < H2; j++) {
                W2[i][j] = low + range * rng.nextDouble();
            }
        }

        for (int i = 0; i < H2; i++) {
            for (int j = 0; j < H3; j++) {
                W3[i][j] = low + range * rng.nextDouble();
            }
        }

        for (int i = 0; i < H3; i++) {
            for (int j = 0; j < K; j++) {
                W4[i][j] = low + range * rng.nextDouble();
            }
        }

        for (int i = 0; i < H1; i++) {
            w0Hidden1[i] = low + range * rng.nextDouble();
        }

        for (int i = 0; i < H2; i++) {
            w0Hidden2[i] = low + range * rng.nextDouble();
        }

        for (int i = 0; i < H3; i++) {
            w0Hidden3[i] = low + range * rng.nextDouble();
        }

        for (int i = 0; i < K; i++) {
            w0Out[i] = low + range * rng.nextDouble();
        }
    }

    private double act(double u, String kind) {

        if ("relu".equals(kind)) {
            if (u > 0.0) {
                return u;
            } else {
                return 0.0;
            }
        }

        if ("tanh".equals(kind)) {
            return Math.tanh(u);
        }

        return logistic(u);
    }

    private double logistic(double u) {
        return 1.0 / (1.0 + Math.exp(-u));
    }

    // The derivative is expressed in terms of the activation output.
    private double activationDerivative(double a, String kind) {

        if ("relu".equals(kind)) {
            if (a > 0.0) {
                return 1.0;
            } else {
                return 0.0;
            }
        }

        if ("tanh".equals(kind)) {
            return 1.0 - a * a;
        }

        return a * (1.0 - a);
    }

    // Compute activations from input to output.
    public void forwardPass(double[] x) {

        for (int j = 0; j < H1; j++) {
            double u = w0Hidden1[j];
            for (int i = 0; i < d; i++) {
                u = u + x[i] * W1[i][j];
            }
            hiddenOutput1[j] = act(u, act1);
        }

        for (int j = 0; j < H2; j++) {
            double u = w0Hidden2[j];
            for (int i = 0; i < H1; i++) {
                u = u + hiddenOutput1[i] * W2[i][j];
            }
            hiddenOutput2[j] = act(u, act2);
        }

        for (int j = 0; j < H3; j++) {
            double u = w0Hidden3[j];
            for (int i = 0; i < H2; i++) {
                u = u + hiddenOutput2[i] * W3[i][j];
            }
            hiddenOutput3[j] = act(u, act3);
        }

        for (int k = 0; k < K; k++) {
            double u = w0Out[k];
            for (int j = 0; j < H3; j++) {
                u = u + hiddenOutput3[j] * W4[j][k];
            }
            output[k] = logistic(u);
        }
    }

    // Requires a forward pass for the same sample; accumulates gradients.
    public double backprop(double[] x, double[] t) {
        // Half sum of squared output errors for this sample.
        double sampleError = 0.0;

        // Output layer.
        for (int k = 0; k < K; k++) {
            double e = t[k] - output[k];
            sampleError = sampleError + 0.5 * e * e;
            double sigmoidDerivative = output[k] * (1.0 - output[k]);

            outputError[k] = -(e) * sigmoidDerivative;

            for (int j = 0; j < H3; j++) {
                gradWHidden3Output[j][k] = gradWHidden3Output[j][k] + hiddenOutput3[j] * outputError[k];
            }
            gradBOutput[k] = gradBOutput[k] + outputError[k];
        }

        // Propagate the output-layer error to the third hidden layer.
        for (int j = 0; j < H3; j++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                s = s + W4[j][k] * outputError[k];
            }
            hidden3Error[j] = s * activationDerivative(hiddenOutput3[j], act3);
        }
        for (int j = 0; j < H2; j++) {
            for (int k = 0; k < H3; k++) {
                gradWHidden2Hidden3[j][k] = gradWHidden2Hidden3[j][k] + hiddenOutput2[j] * hidden3Error[k];
            }
        }
        for (int k = 0; k < H3; k++) {
            gradBHidden3[k] = gradBHidden3[k] + hidden3Error[k];
        }

        // Propagate errors to the second hidden layer.
        for (int j = 0; j < H2; j++) {
            double s = 0.0;
            for (int k = 0; k < H3; k++) {
                s = s + W3[j][k] * hidden3Error[k];
            }
            hidden2Error[j] = s * activationDerivative(hiddenOutput2[j], act2);
        }
        for (int j = 0; j < H1; j++) {
            for (int k = 0; k < H2; k++) {
                gradWHidden1Hidden2[j][k] = gradWHidden1Hidden2[j][k] + hiddenOutput1[j] * hidden2Error[k];
            }
        }
        for (int k = 0; k < H2; k++) {
            gradBHidden2[k] = gradBHidden2[k] + hidden2Error[k];
        }

        // Propagate errors to the first hidden layer.
        for (int j = 0; j < H1; j++) {
            double s = 0.0;
            for (int k = 0; k < H2; k++) {
                s = s + W2[j][k] * hidden2Error[k];
            }
            hidden1Error[j] = s * activationDerivative(hiddenOutput1[j], act1);
        }
        for (int i = 0; i < d; i++) {
            for (int k = 0; k < H1; k++) {
                gradWInputHidden1[i][k] = gradWInputHidden1[i][k] + x[i] * hidden1Error[k];
            }
        }
        for (int j = 0; j < H1; j++) {
            gradBHidden1[j] = gradBHidden1[j] + hidden1Error[j];
        }

        return sampleError;
    }

    // Accumulate sample losses during each epoch and update per mini-batch.
    public void train(double[][] X, double[][] T, int N) {
        double prevTotalError = Double.POSITIVE_INFINITY;
        int epoch = 0;

        while (true) {
            double totalError = 0.0;
            int inBatch = 0;

            for (int i = 0; i < N; i++) {
                forwardPass(X[i]);
                totalError = totalError + backprop(X[i], T[i]);
                inBatch = inBatch + 1;

                if (inBatch == batchSize || i == N - 1) {
                    updateWeights();
                    inBatch = 0;
                }
            }

            System.out.println("Epoch " + (epoch + 1) + ": Error = " + totalError);

            boolean enough = (epoch + 1) >= minEpochs;
            double diff = Math.abs(prevTotalError - totalError);
            if (enough && diff < stoppingThreshold) {
                break;
            }

            epoch = epoch + 1;
            prevTotalError = totalError;
            if (epoch >= maxEpochs) {
                break;
            }
        }
    }

    // Apply the summed gradients and reset the accumulators for the next batch.
    private void updateWeights() {

        for (int i = 0; i < d; i++) {
            for (int j = 0; j < H1; j++) {
                W1[i][j] = W1[i][j] - learningRate * gradWInputHidden1[i][j];
                gradWInputHidden1[i][j] = 0.0;
            }
        }
        for (int j = 0; j < H1; j++) {
            w0Hidden1[j] = w0Hidden1[j] - learningRate * gradBHidden1[j];
            gradBHidden1[j] = 0.0;
        }

        for (int i = 0; i < H1; i++) {
            for (int j = 0; j < H2; j++) {
                W2[i][j] = W2[i][j] - learningRate * gradWHidden1Hidden2[i][j];
                gradWHidden1Hidden2[i][j] = 0.0;
            }
        }
        for (int j = 0; j < H2; j++) {
            w0Hidden2[j] = w0Hidden2[j] - learningRate * gradBHidden2[j];
            gradBHidden2[j] = 0.0;
        }

        for (int i = 0; i < H2; i++) {
            for (int j = 0; j < H3; j++) {
                W3[i][j] = W3[i][j] - learningRate * gradWHidden2Hidden3[i][j];
                gradWHidden2Hidden3[i][j] = 0.0;
            }
        }
        for (int j = 0; j < H3; j++) {
            w0Hidden3[j] = w0Hidden3[j] - learningRate * gradBHidden3[j];
            gradBHidden3[j] = 0.0;
        }

        for (int i = 0; i < H3; i++) {
            for (int j = 0; j < K; j++) {
                W4[i][j] = W4[i][j] - learningRate * gradWHidden3Output[i][j];
                gradWHidden3Output[i][j] = 0.0;
            }
        }
        for (int j = 0; j < K; j++) {
            w0Out[j] = w0Out[j] - learningRate * gradBOutput[j];
            gradBOutput[j] = 0.0;
        }
    }

    public int predict(double[] x) {
        forwardPass(x);
        int best = 0;
        for (int k = 1; k < K; k++) {
            if (output[k] > output[best]) {
                best = k;
            }
        }
        // Convert the zero-based output index to a class label (1 to K).
        return best + 1;
    }

    public double evaluateAccuracy(double[][] X, int[] y, int N) {
        int correct = 0;
        for (int i = 0; i < N; i++) {
            if (predict(X[i]) == y[i]) {
                correct = correct + 1;
            }
        }
        return 100.0 * ((double) correct) / ((double) N);
    }
}
