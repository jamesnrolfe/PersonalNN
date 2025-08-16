import random

class Edge:
    def __init__(self):
        self.weight = random.uniform(-1.0, 1.0)
        # Remove bias from Edge - it should belong to the Neuron
        