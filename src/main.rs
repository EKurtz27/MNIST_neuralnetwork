use ndarray::{s, Array, Array2};
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;
use std::{error::Error, fs::File};


struct NeuralNetwork {
    input_size: usize,
    layer1_size: usize,
    layer2_size: usize,
    output_size: usize,
    learning_rate: f32,
    weights_input_to_layer1: Array2<f32>,
    weights_layer1_to_layer2: Array2<f32>,
    weights_layer2_to_output: Array2<f32>,
}

impl NeuralNetwork {
    fn new(input_size: usize, layer1_size: usize, layer2_size:usize, output_size: usize, learning_rate: f32) -> Self {
        // Initialize the weights for the input and hidden layers randomly between 0 and 0.1.
        let weights_input_to_layer1 = Array::random((input_size, layer1_size), Uniform::new(-0.5, 0.5));
        let weights_layer1_to_layer2 = Array::random((layer1_size, layer2_size), Uniform::new(-0.5, 0.5));
        let weights_layer2_to_output =
            Array::random((layer2_size, output_size), Uniform::new(-0.5, 0.5));

        // Return a neural network that has the randomly initialized weights.
        NeuralNetwork {
            input_size,
            layer1_size,
            layer2_size,
            output_size,
            learning_rate,
            weights_input_to_layer1,
            weights_layer1_to_layer2,
            weights_layer2_to_output,
        }
    }

    // Forward propagation.  Returns all of the intermediate and final outputs.
    // Currently commented out to avoid compilations errors
    fn forward(&self, input: &Array2<f32>) -> (Array2<f32>, Array2<f32>, Array2<f32>) 
    {
        let z1 = input.dot(&self.weights_input_to_layer1);
        let a1 = sigmoid(&z1);

        let z2 = a1.dot(&self.weights_layer1_to_layer2);
        let a2 = sigmoid(&z2);

        let z3 = a2.dot(&self.weights_layer2_to_output);
        let final_output = sigmoid(&z3);
        
        (a1, a2, final_output)
    } 

    // Backpropagation pass through the network. No return values but it is supposed to
    // update all weights.  It accepts the input, intermediate outputs and final outputs
    // as parameters as well as the target values.
    fn backward(
        &mut self,
        input: &Array2<f32>,
        layer1_output: &Array2<f32>,
        layer2_output: &Array2<f32>,
        final_output: &Array2<f32>,
        target: &Array2<f32>,
    ) {
        //Gradient for output layer
        let final_layer_error = target - final_output;
        //Gradient for weight H2 -> output
        let final_layer_gradient = &final_layer_error * sigmoid_deriv(&final_output);
        
        //Backpropagate to hidden layer 2
        let layer2_error = final_layer_gradient.dot(&self.weights_layer2_to_output.t());
        let layer2_gradient = &layer2_error * &sigmoid_deriv(layer2_output);
        
        //Backpropagate to hidden layer 1
        let layer1_error = layer2_gradient.dot(&self.weights_layer1_to_layer2.t());
        let layer1_gradient = &layer1_error * &sigmoid_deriv(layer1_output);

        //Update weights using gradient descent
        let d_weights3 = layer2_output.t().dot(&final_layer_gradient);
        self.weights_layer2_to_output += &(d_weights3 * self.learning_rate);
        
        let d_weights2 = layer1_output.t().dot(&layer2_gradient);
        self.weights_layer1_to_layer2 += &(d_weights2 * self.learning_rate);

        let d_weights1 = &input.t().dot(&layer1_gradient);
        self.weights_input_to_layer1 +=  &(d_weights1 * self.learning_rate);
    }
}

fn csv_to_labels_and_data (path: &str) -> (Array2<f32>, Array2<f32>) {
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(b',')
        .has_headers(false)
        .flexible(true)
        .from_path(path)
        .unwrap();
    let mut labels = Vec::new();
    let mut number_data = Vec::new();
    for result in rdr.records() {
        let r = result.unwrap();
        let label = r[0].parse::<u8>().unwrap();
        let mut one_hot = vec![0.0; 10];
        one_hot[label as usize] = 1.0;
        labels.extend(one_hot);

        number_data.extend(r.iter().skip(1).map(|x| x.parse::<f32>().unwrap() / 255.0));
    }
    let num_samples = labels.len() / 10;

    let pixels = Array2::from_shape_vec((num_samples, 784), number_data).unwrap();
    let labels_one_hot = Array2::from_shape_vec((num_samples, 10), labels).unwrap();
    (labels_one_hot, pixels)
}

fn sigmoid(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|a| 1.0/ (1.0 + (-a).exp()))
}

fn sigmoid_deriv(x: &Array2<f32>) -> Array2<f32> {
    x * &(1.0 - x)
}

fn evaluate_accuracy(predictions: &Array2<f32>, targets: &Array2<f32>) -> f32 {
    let pred_labels = predictions
        .outer_iter()
        .map(|row| row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0);

    let true_labels = targets
        .outer_iter()
        .map(|row| row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0);

    let correct = pred_labels.zip(true_labels).filter(|(p, t)| p == t).count();
    correct as f32 / predictions.nrows() as f32
}

fn main() {
    let mut network = NeuralNetwork::new(784, 100, 200, 10, 0.1);
    let (labels, data) = csv_to_labels_and_data("MNIST_CSV\\mnist_train.csv");

    let batch_size = 1;
    let num_samples = data.nrows();
    
    for _epoch in 0..3 {
        for start in (0..num_samples).step_by(batch_size) {
            let end = (start + batch_size).min(num_samples); // Check to make sure we don't go out of bounds

            let batch_data = data.slice(s![start..end, ..]).to_owned();
            let batch_labels = labels.slice(s![start..end, ..]).to_owned();
            let (l1, l2, f) = network.forward(&batch_data);
            network.backward(&batch_data, &l1, &l2, &f, &batch_labels);
        }
        println!("Epoch done")
    }

    let (test_labels, test_data) = csv_to_labels_and_data("MNIST_CSV\\mnist_test.csv");
    let (_, _, test_pred) = network.forward(&test_data);


    let acc = evaluate_accuracy(&test_pred, &test_labels);
    println!("Accuracy: {:.2}%", acc * 100.0);

}
