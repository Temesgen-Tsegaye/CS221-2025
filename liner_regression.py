import random

from dataclasses import dataclass
from typing import TypedDict

class Gradient(TypedDict):
    weight_gradient: float
    intercept_gradient: float
@dataclass
class ExampleData:
    input:float
    output:float



def get_dummy_training_data():
    data = []

    for i in range(1, 1001):
        noise = random.uniform(-5, 5)

        data.append(
            ExampleData(
                input=float(i),
                output=3 * i + 2 + noise
            )
        )

    return data


@dataclass 
class Parameters:
    weight:float
    bias:float


# assume initial weights 
# pridict  
class  LinerRegression:


    def compute_pridiction(self,parameters:Parameters,data:list[ExampleData])->list[ExampleData]:
        result:list[ExampleData]=[]
        
        for elemt in data:
            result.append(ExampleData(input=elemt.input,output=parameters.weight*elemt.input+parameters.bias))

        return result

    

    def compute_loss(self,prameters:Parameters,data:list[ExampleData]):
        new_result=self.compute_pridiction(prameters,data)
        total_loss=0
        for i,elem in enumerate(data):
            total_loss+=(elem.output-new_result[i].output)**2

        return total_loss/len(data)
    def compute_loss_gradient(self,parameters:Parameters,data:list[ExampleData])->Gradient:
        weight_gradient=0
        intercept_gradient=0
        new_result=self.compute_pridiction(parameters,data)
        for i,elem in enumerate(data):
            weight_gradient+=(new_result[i].output-elem.output)*elem.input
            intercept_gradient+=(new_result[i].output-elem.output)
        return {
         "weight_gradient": weight_gradient * 2 / len(data),
        "intercept_gradient": intercept_gradient * 2 / len(data)
          }




        


    def optimize(self,parameters:Parameters,data:list[ExampleData]):

        # calculate loss
        loss=self.compute_loss(parameters,data)
        loss_threshold=1
        max_itr=1000_000_000
        learn_rate=0.01
        weight=parameters.weight
        bias=parameters.bias
        loss=self.compute_loss(parameters,data)
        
        while(loss>loss_threshold and max_itr>=0 ):
            loss_gradient=self.compute_loss_gradient(parameters,data)
            new_weight=weight-learn_rate*loss_gradient["weight_gradient"]
            new_bias=bias-learn_rate*loss_gradient["intercept_gradient"]
            loss=self.compute_loss(Parameters(weight=new_weight,bias=new_bias),data)
            max_itr-=1
            # print(f"loss:{loss} weight:{new_weight} bias:{new_bias}")


        return Parameters(weight=new_weight,bias=new_bias),loss


        


liner_regression=LinerRegression()
print(liner_regression.optimize(Parameters(weight=0,bias=0),get_dummy_training_data()))

    






