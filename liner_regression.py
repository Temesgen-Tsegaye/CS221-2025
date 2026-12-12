
import random

from dataclasses import dataclass
from typing import TypedDict

import numpy as np


class Gradient(TypedDict):
    weight_gradient: float
    intercept_gradient: float


@dataclass
class ExampleData:
    input: float
    output: float


def get_dummy_training_data():
    data = []

    for i in range(1, 1001):
        noise = random.uniform(-5, 5)

        data.append(
            ExampleData(
                input=float(i),
                output=3 * i + noise
            )
        )

    return data


@dataclass
class Parameters:
    weight: float
    bias: float


# ============================================================
# ORIGINAL IMPLEMENTATION (PRESERVED)
# ============================================================

# class LinerRegression:
#
#     def compute_pridiction(
#         self,
#         parameters: Parameters,
#         data: list[ExampleData]
#     ) -> list[ExampleData]:
#
#         result: list[ExampleData] = []
#
#         for elemt in data:
#             result.append(
#                 ExampleData(
#                     input=elemt.input,
#                     output=parameters.weight * elemt.input + parameters.bias
#                 )
#             )
#
#         return result
#
#     def compute_loss(self, prameters: Parameters, data: list[ExampleData]):
#         new_result = self.compute_pridiction(prameters, data)
#         total_loss = 0
#
#         for i, elem in enumerate(data):
#             total_loss += (elem.output - new_result[i].output) ** 2
#
#         return total_loss / len(data)
#
#     def compute_loss_gradient(
#         self,
#         parameters: Parameters,
#         data: list[ExampleData]
#     ) -> Gradient:
#
#         weight_gradient = 0
#         intercept_gradient = 0
#         new_result = self.compute_pridiction(parameters, data)
#
#         for i, elem in enumerate(data):
#             weight_gradient += (
#                 new_result[i].output - elem.output
#             ) * elem.input
#
#             intercept_gradient += (
#                 new_result[i].output - elem.output
#             )
#
#         return {
#             "weight_gradient": weight_gradient * 2 / len(data),
#             "intercept_gradient": intercept_gradient * 2 / len(data)
#         }
#
#     def optimize(self, parameters: Parameters, data: list[ExampleData]):
#
#         gradient_threshold = 0.05
#         loss_threshold = 1
#         learn_rate = 0.000001
#
#         weight = parameters.weight
#         bias = parameters.bias
#
#         loss = self.compute_loss(parameters, data)
#
#         loss_gradient = self.compute_loss_gradient(parameters, data)
#
#         gradient_magnitude = (
#             loss_gradient["weight_gradient"] ** 2
#             + loss_gradient["intercept_gradient"] ** 2
#         ) ** 0.5
#
#         while loss > loss_threshold and gradient_magnitude > gradient_threshold:
#
#             new_weight = weight - learn_rate * loss_gradient["weight_gradient"]
#             new_bias = bias - learn_rate * loss_gradient["intercept_gradient"]
#
#             weight = new_weight
#             bias = new_bias
#
#             parameters = Parameters(weight=weight, bias=bias)
#
#             loss = self.compute_loss(parameters, data)
#
#             loss_gradient = self.compute_loss_gradient(parameters, data)
#
#             gradient_magnitude = (
#                 loss_gradient["weight_gradient"] ** 2
#                 + loss_gradient["intercept_gradient"] ** 2
#             ) ** 0.5
#
#             print(gradient_magnitude)
#
#         return Parameters(weight=weight, bias=bias), loss


# ============================================================
# NUMPY IMPLEMENTATION
# ============================================================

class LinerRegression:

    def compute_prediction(
        self,
        parameters: Parameters,
        x: np.ndarray
    ) -> np.ndarray:

        return parameters.weight * x + parameters.bias

    def compute_loss(
        self,
        parameters: Parameters,
        x: np.ndarray,
        y: np.ndarray
    ) -> float:

        predictions = self.compute_prediction(parameters, x)

        errors = predictions - y

        return float(np.mean(errors ** 2))

    def compute_loss_gradient(
        self,
        parameters: Parameters,
        x: np.ndarray,
        y: np.ndarray
    ) -> Gradient:

        predictions = self.compute_prediction(parameters, x)

        errors = predictions - y

        weight_gradient = 2 * np.mean(errors * x)

        intercept_gradient = 2 * np.mean(errors)

        return {
            "weight_gradient": float(weight_gradient),
            "intercept_gradient": float(intercept_gradient)
        }

    def optimize(
        self,
        parameters: Parameters,
        data: list[ExampleData]
    ):

        gradient_threshold = 0.05
        loss_threshold = 1
        learn_rate = 0.000001

        # Convert list of dataclasses into NumPy arrays
        x = np.array([elem.input for elem in data], dtype=np.float64)
        y = np.array([elem.output for elem in data], dtype=np.float64)

        weight = parameters.weight
        bias = parameters.bias

        loss = self.compute_loss(parameters, x, y)

        loss_gradient = self.compute_loss_gradient(parameters, x, y)

        gradient_magnitude = np.hypot(
            loss_gradient["weight_gradient"],
            loss_gradient["intercept_gradient"]
        )

        while loss > loss_threshold and gradient_magnitude > gradient_threshold:

            weight -= learn_rate * loss_gradient["weight_gradient"]

            bias -= learn_rate * loss_gradient["intercept_gradient"]

            parameters = Parameters(weight=weight, bias=bias)

            loss = self.compute_loss(parameters, x, y)

            loss_gradient = self.compute_loss_gradient(parameters, x, y)

            gradient_magnitude = np.hypot(
                loss_gradient["weight_gradient"],
                loss_gradient["intercept_gradient"]
            )

            print(
                f"Loss: {loss:.6f}, "
                f"Gradient: {gradient_magnitude:.6f}"
            )

        return Parameters(weight=weight, bias=bias), loss


# ============================================================
# EXECUTION
# ============================================================

liner_regression = LinerRegression()

result = liner_regression.optimize(
    Parameters(weight=0, bias=0),
    get_dummy_training_data()
)

print(result)
