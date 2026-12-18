from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExampleData:
    x: np.ndarray
    target_y: float  # Binary label in {-1, +1}


@dataclass
class Parameters:
    weight: np.ndarray
    bias: float


class LogisticRegression:
    """Binary logistic regression based on the CS221 linear classification lecture."""

    def logistic(self, logit):
        return 1.0 / (1.0 + np.exp(-logit))

    def gradient_logistic(self, logit):
        prob = self.logistic(logit)
        return prob * (1 - prob)

    def binary_classifier(
        self,
        parameters: Parameters,
        x: np.ndarray
    ):
        logit = np.asarray(x) @ parameters.weight + parameters.bias
        prediction = np.where(logit > 0, 1, -1)
        if np.ndim(prediction) == 0:
            return int(prediction)
        return prediction

    def logistic_loss(
        self,
        example: ExampleData,
        parameters: Parameters
    ) -> float:
        logit = example.x @ parameters.weight + parameters.bias
        return float(np.logaddexp(0.0, -logit))

    def average_loss(
        self,
        parameters: Parameters,
        training_data: list[ExampleData]
    ) -> float:
        losses = [
            self.logistic_loss(example, parameters)
            for example in training_data
        ]
        return float(np.mean(losses))

    def gradient_logistic_loss(
        self,
        example: ExampleData,
        parameters: Parameters
    ) -> Parameters:
        logit = example.x @ parameters.weight + parameters.bias
        margin = logit * example.target_y

        grad_margin = -self.logistic(-margin)
        grad_weight = example.target_y * example.x * grad_margin
        grad_bias = example.target_y * grad_margin

        return Parameters(
            weight=grad_weight,
            bias=float(grad_bias)
        )

    def gradient_average_loss(
        self,
        parameters: Parameters,
        training_data: list[ExampleData]
    ) -> Parameters:
        gradients = [
            self.gradient_logistic_loss(example, parameters)
            for example in training_data
        ]

        mean_weight = np.mean(
            [gradient.weight for gradient in gradients],
            axis=0
        )
        mean_bias = np.mean(
            [gradient.bias for gradient in gradients]
        )

        return Parameters(
            weight=mean_weight,
            bias=float(mean_bias)
        )

    def zero_one_loss(
        self,
        parameters: Parameters,
        training_data: list[ExampleData]
    ) -> float:
        losses = [
            int(
                self.binary_classifier(parameters, example.x)
                != example.target_y
            )
            for example in training_data
        ]
        return float(np.mean(losses))

    def optimize(
        self,
        parameters: Parameters,
        training_data: list[ExampleData],
        learning_rate: float = 1.0,
        max_iterations: int = 1000,
        gradient_threshold: float = 1e-6
    ) -> tuple[Parameters, float]:
        weight = np.array(parameters.weight, dtype=np.float64)
        bias = float(parameters.bias)
        parameters = Parameters(weight=weight, bias=bias)

        train_loss = self.average_loss(parameters, training_data)

        for _ in range(max_iterations):
            gradient = self.gradient_average_loss(parameters, training_data)

            gradient_magnitude = np.hypot(
                np.linalg.norm(gradient.weight),
                gradient.bias
            )

            if gradient_magnitude <= gradient_threshold:
                break

            parameters = Parameters(
                weight=parameters.weight - learning_rate * gradient.weight,
                bias=parameters.bias - learning_rate * gradient.bias
            )
            train_loss = self.average_loss(parameters, training_data)

        return parameters, train_loss



LogisticClassification = LogisticRegression
