"""Historical-style forward-pass cases for the compiler test and benchmark suite."""
from examples import historical_mnist, historical_resnet, historical_transformer


def cases():
    return (*historical_mnist.cases(), historical_resnet.case(), historical_transformer.case())
