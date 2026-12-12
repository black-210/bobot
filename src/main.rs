use std::ops::IndexMut;

use mathru::{algebra::linear::matrix::General, matrix};
mod hardware;

fn xor_network(inputs: &General<f64>) -> General<f64> {
    assert_eq!(inputs.ncols(), 2, "XOR expects exactly two input columns");

    let mut predictions = Vec::with_capacity(inputs.nrows());
    for row in 0..inputs.nrows() {
        let left = inputs[[row, 0]];
        let right = inputs[[row, 1]];
        assert!(
            (left == 0.0 || left == 1.0) && (right == 0.0 || right == 1.0),
            "XOR inputs must be binary values (0 or 1)"
        );

        let either = if left + right >= 1.0 { 1.0 } else { 0.0 };
        let both = if left + right >= 2.0 { 1.0 } else { 0.0 };
        predictions.push(either - both);
    }

    General::new(inputs.nrows(), 1, predictions)
}

fn main() {
    let inputs = matrix![
        0.0, 0.0;
        0.0, 1.0;
        1.0, 0.0;
        1.0, 1.0
    ];
    let predictions = xor_network(&inputs);

    println!("XOR Network Predictions:");
    for row in 0..predictions.nrows() {
        println!(
            "Input: ({}, {}) => Output: {}",
            inputs[[row, 0]],
            inputs[[row, 1]],
            predictions[[row, 0]]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xor_network() {
        let inputs = matrix![
            0.0, 0.0;
            0.0, 1.0;
            1.0, 0.0;
            1.0, 1.0
        ];
        let expected_outputs = matrix![
            0.0;
            1.0;
            1.0;
            0.0
        ];

        let predictions = xor_network(&inputs);

        for row in 0..predictions.nrows() {
            assert_eq!(predictions[[row, 0]], expected_outputs[[row, 0]]);
        }
    }

    #[test]
    #[should_panic(expected = "XOR expects exactly two input columns")]
    fn rejects_inputs_with_the_wrong_number_of_columns() {
        let inputs = matrix![
            0.0;
            1.0
        ];

        xor_network(&inputs);
    }

    #[test]
    #[should_panic(expected = "XOR inputs must be binary values")]
    fn rejects_non_binary_inputs() {
        let inputs = matrix![
            0.0, 0.5
        ];

        xor_network(&inputs);
    }
}
