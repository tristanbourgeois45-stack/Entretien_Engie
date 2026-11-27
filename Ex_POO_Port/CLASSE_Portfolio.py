
from CLASSE_WD import WeatherDerivative

class Portfolio():

    def __init__(self, positions):
        self.positions = positions

    def add(self,produit,quantité):
        self.positions.append((produit,quantité))
        return self.positions

    def total_payoff(self,index):
        return sum(produit.payoff(index) * quantité for produit,quantité in self.positions)